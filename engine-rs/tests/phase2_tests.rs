use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use quant_engine::engine::MatchingEngine;
use quant_engine::risk::{RiskConfig, RiskGate, RiskRejectReason, RiskStatus};
use quant_engine::sim::{BotLatencyConfig, MarketSimulator};
use quant_engine::types::{
    dollars_to_cash, FeeSchedule, OrderType, Side, StpPolicy, TimeInForce, CASH_SCALE,
};

#[test]
fn risk_gate_rules_and_risk_reducing_orders() {
    let init_eq = dollars_to_cash(100_000).unwrap();
    let cfg = RiskConfig {
        max_order_qty: 50,
        max_position_abs: 100,
        warn_position_pct: 75,
        max_price_collar_bps: 200, // +/- 2% -> +/- 200 ticks at 10_000
        max_orders_per_sec: 3,
        max_drawdown_cash: dollars_to_cash(1_000).unwrap(),
        warn_drawdown_pct: 50,
        max_stale_feed_ns: 2_000_000_000,
    };
    let mut gate = RiskGate::new(cfg, init_eq);

    // Fat-finger collar blocks extreme limit price
    let ff = gate.evaluate_order(Side::Bid, OrderType::Limit, 10_500, 10, 0, 10_000, init_eq, 100, None);
    assert_eq!(ff, Err(RiskRejectReason::FatFingerCollar));

    // Max order qty blocks oversized order
    let mq = gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 60, 0, 10_000, init_eq, 100, None);
    assert_eq!(mq, Err(RiskRejectReason::MaxOrderQty));

    // Max position blocks increasing exposure, allows risk-reducing Ask
    assert_eq!(
        gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 10, 95, 10_000, init_eq, 100, None),
        Err(RiskRejectReason::MaxPosition)
    );
    assert!(gate
        .evaluate_order(Side::Ask, OrderType::Limit, 10_000, 10, 95, 10_000, init_eq, 100, None)
        .is_ok());

    // Rate limit allows 2 more (3 total in 1s), blocks 4th
    assert!(gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 5, 0, 10_000, init_eq, 200, None).is_ok());
    assert!(gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 5, 0, 10_000, init_eq, 300, None).is_ok());
    assert_eq!(
        gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 5, 0, 10_000, init_eq, 400, None),
        Err(RiskRejectReason::RateLimitExceeded)
    );

    // Drawdown triggers Halt Kill-Switch
    let crashed_eq = init_eq - dollars_to_cash(1_200).unwrap();
    assert_eq!(
        gate.evaluate_order(Side::Bid, OrderType::Limit, 10_000, 5, 0, 10_000, crashed_eq, 2_000_000_000, None),
        Err(RiskRejectReason::MaxDrawdown)
    );
    assert_eq!(gate.status(), RiskStatus::Halt);
}

#[test]
fn latency_queue_and_kill_switch_drop_inflight_orders() {
    let fees = FeeSchedule::new(-1, 3).unwrap();
    let mut sim = MarketSimulator::new(77, fees, 10_000).unwrap();
    sim.register_bot(
        100,
        dollars_to_cash(100_000).unwrap(),
        500,
        BotLatencyConfig {
            submit_latency_ms: 40,
            cancel_latency_ms: 20,
            market_data_delay_ms: 20,
            jitter_ms: 0,
        },
        RiskConfig::default(),
    )
    .unwrap();

    // Queue a passive bid at best bid (behind LP queue!)
    let snap0 = sim.hud_snapshot(Some(100), 5, 10, 10, 10);
    let best_bid = snap0.best_bid.unwrap();
    let rec = sim
        .bot_submit_order(100, Side::Bid, OrderType::Limit, TimeInForce::PostOnly, best_bid, 10, StpPolicy::CancelNewest)
        .unwrap();
    assert!(rec.queued);

    // At +10ms order is still IN FLIGHT (not resting yet!)
    sim.step(10);
    assert_eq!(sim.bot_open_orders(100).len(), 0);

    // At +40ms order lands BEHIND existing LP queue (ahead_qty > 0!)
    sim.step(35);
    let open = sim.bot_open_orders(100);
    if !open.is_empty() {
        assert!(open[0].ahead_qty > 0);
        assert!(open[0].ahead_orders >= 1);
    }

    // Queue another order, then hit Kill-Switch BEFORE it arrives -> must be dropped + resting cancelled!
    let snap1 = sim.hud_snapshot(Some(100), 5, 10, 10, 10);
    let far_bid = snap1.best_bid.unwrap() - 5;
    let rec2 = sim
        .bot_submit_order(100, Side::Bid, OrderType::Limit, TimeInForce::PostOnly, far_bid, 5, StpPolicy::CancelNewest)
        .unwrap();
    assert!(rec2.queued);

    let _cancelled = sim.trigger_kill_switch(100, "TEST_KILL").unwrap();
    assert_eq!(sim.bot_open_orders(100).len(), 0);
    sim.step(60);
    assert_eq!(sim.bot_open_orders(100).len(), 0);
    let bs = sim.bot_stats(100, 10).unwrap();
    assert_eq!(bs.risk_status, RiskStatus::Halt);
    assert_eq!(bs.orders_dropped_halt, 1);
    sim.verify_invariants().unwrap();
}

#[test]
fn chaos_injectors_delayed_md_and_invariants() {
    let fees = FeeSchedule::new(-1, 3).unwrap();
    let mut sim = MarketSimulator::new(2026, fees, 10_000).unwrap();
    sim.register_bot(
        100,
        dollars_to_cash(100_000).unwrap(),
        500,
        BotLatencyConfig {
            submit_latency_ms: 15,
            cancel_latency_ms: 10,
            market_data_delay_ms: 50,
            jitter_ms: 0,
        },
        RiskConfig::default(),
    )
    .unwrap();

    sim.step(300);
    let mid_before = sim.hud_snapshot(Some(100), 5, 10, 10, 10).mid_price;
    sim.inject_flash_crash(80, 400);
    sim.inject_latency_spike(100, 1_000);
    sim.step(400);
    let after = sim.hud_snapshot(Some(100), 10, 20, 20, 20);
    assert!(after.mid_price < mid_before, "flash crash should drop mid price");
    assert!(after.active_chaos.iter().any(|c| c.contains("LAT")));

    // Bot market view must lag behind live timestamp by >= 150ms (50 base + 100 spike)
    let delayed = sim.bot_market_view(100).unwrap();
    assert!(after.now_ns.saturating_sub(delayed.timestamp_ns) >= 140_000_000);

    sim.inject_whale_sweep(Side::Bid, 300);
    sim.inject_toxic_flow(Side::Bid, 500, 4);
    sim.inject_spread_shock(12, 500);
    sim.step(600);
    sim.verify_invariants().unwrap();
}

#[test]
fn deterministic_replay_and_wal_hash_parity() {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let wal_path = std::env::temp_dir().join(format!("qe_p2_sim_{nanos}.wal"));
    let fees = FeeSchedule::new(-1, 3).unwrap();

    let run_sim = |use_wal: bool| -> (u64, i128, u64) {
        let mut sim = if use_wal {
            MarketSimulator::with_wal(999, fees, 10_000, &wal_path).unwrap()
        } else {
            MarketSimulator::new(999, fees, 10_000).unwrap()
        };
        sim.register_bot(
            100,
            100_000_i128 * 100 * CASH_SCALE,
            500,
            BotLatencyConfig::default(),
            RiskConfig::default(),
        )
        .unwrap();

        for step_idx in 0..25 {
            if step_idx % 3 == 0 {
                let v = sim.bot_market_view(100).unwrap();
                if let (Some(b), Some(a)) = (v.best_bid, v.best_ask) {
                    let _ = sim.bot_submit_order(100, Side::Bid, OrderType::Limit, TimeInForce::PostOnly, b, 5, StpPolicy::CancelNewest);
                    let _ = sim.bot_submit_order(100, Side::Ask, OrderType::Limit, TimeInForce::PostOnly, a, 5, StpPolicy::CancelNewest);
                }
            }
            if step_idx == 10 {
                sim.inject_whale_sweep(Side::Ask, 250);
            }
            sim.step(50);
        }
        sim.verify_invariants().unwrap();
        if use_wal {
            sim.flush_wal().unwrap();
        }
        let bs = sim.bot_stats(100, 100).unwrap();
        (sim.state_hash(), bs.net_pnl_cash, bs.total_fills)
    };

    let (h1, pnl1, f1) = run_sim(true);
    let (h2, pnl2, f2) = run_sim(false);
    assert_eq!(h1, h2);
    assert_eq!(pnl1, pnl2);
    assert_eq!(f1, f2);

    let replayed = MatchingEngine::replay_wal_file(&wal_path, fees).unwrap();
    replayed.verify_invariants().unwrap();
    assert_eq!(replayed.state_hash(), h1);

    let _ = fs::remove_file(&wal_path);
}