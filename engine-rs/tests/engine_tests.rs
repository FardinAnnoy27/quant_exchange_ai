use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use quant_engine::engine::MatchingEngine;
use quant_engine::types::{
    dollars_to_cash, CancelReason, CancelRequest, EngineEvent, FeeSchedule, OrderRequest,
    OrderType, RejectReason, Side, StpPolicy, TimeInForce, CASH_SCALE,
};
use quant_engine::wal::crc32;

fn make_order(
    order_id: u64,
    account_id: u32,
    side: Side,
    order_type: OrderType,
    tif: TimeInForce,
    price: i64,
    qty: i64,
    stp: StpPolicy,
) -> OrderRequest {
    OrderRequest {
        order_id,
        account_id,
        side,
        order_type,
        tif,
        price,
        qty,
        stp,
        timestamp_ns: order_id * 100,
    }
}

fn setup_engine(fees: FeeSchedule) -> MatchingEngine {
    let mut eng = MatchingEngine::new(fees);
    let cash = dollars_to_cash(100_000).unwrap();
    for a in 1..=4 {
        eng.create_account(a, cash, 1_000).unwrap();
    }
    eng
}

#[test]
fn crc32_matches_ieee_vector() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn fifo_priority_and_queue_position() {
    let mut eng = setup_engine(FeeSchedule::default());

    eng.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest));
    eng.submit_order(make_order(2, 2, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 15, StpPolicy::CancelNewest));
    eng.submit_order(make_order(3, 3, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 5, StpPolicy::CancelNewest));

    assert_eq!(eng.queue_position(1), Some((0, 0)));
    assert_eq!(eng.queue_position(2), Some((10, 1)));
    assert_eq!(eng.queue_position(3), Some((25, 2)));

    // Buyer hits 12 shares -> fills all 10 of order 1, then 2 of order 2.
    let rep = eng.submit_order(make_order(4, 4, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 12, StpPolicy::CancelNewest));
    assert_eq!(rep.filled_qty, 12);
    assert_eq!(rep.fills.len(), 2);
    assert_eq!(rep.fills[0].maker_order_id, 1);
    assert_eq!(rep.fills[0].qty, 10);
    assert_eq!(rep.fills[1].maker_order_id, 2);
    assert_eq!(rep.fills[1].qty, 2);

    assert_eq!(eng.queue_position(1), None);
    assert_eq!(eng.queue_position(2), Some((0, 0)));
    assert_eq!(eng.queue_position(3), Some((13, 1)));
    eng.verify_invariants().unwrap();
}

#[test]
fn post_only_fok_ioc_and_market_rules() {
    let mut eng = setup_engine(FeeSchedule::default());

    // Empty market rejected
    let mkt = eng.submit_order(make_order(1, 1, Side::Bid, OrderType::Market, TimeInForce::Ioc, 0, 5, StpPolicy::CancelNewest));
    assert_eq!(mkt.reject_reason, Some(RejectReason::NoLiquidityMarket));

    // Market GTC rejected
    let mkt_gtc = eng.submit_order(make_order(2, 1, Side::Bid, OrderType::Market, TimeInForce::Gtc, 0, 5, StpPolicy::CancelNewest));
    assert_eq!(mkt_gtc.reject_reason, Some(RejectReason::InvalidOrderTypeTif));

    // Resting Ask 10 @ 10_000
    assert!(eng.submit_order(make_order(3, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest)).accepted);

    // Crossing PostOnly rejected without mutating book
    let po = eng.submit_order(make_order(4, 2, Side::Bid, OrderType::Limit, TimeInForce::PostOnly, 10_000, 5, StpPolicy::CancelNewest));
    assert_eq!(po.reject_reason, Some(RejectReason::WouldCrossPostOnly));
    assert_eq!(eng.resting_orders(), 1);

    // FOK too big rejected without partial fill
    let fok = eng.submit_order(make_order(5, 2, Side::Bid, OrderType::Limit, TimeInForce::Fok, 10_000, 11, StpPolicy::CancelNewest));
    assert_eq!(fok.reject_reason, Some(RejectReason::UnfilledFok));
    assert_eq!(eng.resting_orders(), 1);

    // IOC partial fill cancels remainder
    let ioc = eng.submit_order(make_order(6, 2, Side::Bid, OrderType::Limit, TimeInForce::Ioc, 10_000, 15, StpPolicy::CancelNewest));
    assert!(ioc.accepted);
    assert_eq!(ioc.filled_qty, 10);
    assert_eq!(ioc.resting_qty, 0);
    assert!(matches!(ioc.events.last(), Some(EngineEvent::OrderCancelled { remaining_qty: 5, reason: CancelReason::IocRemainder, .. })));
    assert_eq!(eng.resting_orders(), 0);
    eng.verify_invariants().unwrap();
}

#[test]
fn stp_policies_cancel_newest_oldest_and_both() {
    // CancelNewest
    let mut eng = setup_engine(FeeSchedule::default());
    eng.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest));
    let r = eng.submit_order(make_order(2, 1, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest));
    assert_eq!(r.filled_qty, 0);
    assert_eq!(eng.resting_orders(), 1);
    assert!(matches!(r.events.last(), Some(EngineEvent::OrderCancelled { order_id: 2, reason: CancelReason::StpCancelNewest, .. })));
    eng.verify_invariants().unwrap();

    // CancelOldest skips own order and matches external order behind it
    let mut eng2 = setup_engine(FeeSchedule::default());
    eng2.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 5, StpPolicy::CancelOldest));
    eng2.submit_order(make_order(2, 2, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 8, StpPolicy::CancelOldest));
    let r2 = eng2.submit_order(make_order(3, 1, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 8, StpPolicy::CancelOldest));
    assert_eq!(r2.filled_qty, 8);
    assert_eq!(r2.fills[0].maker_order_id, 2);
    assert_eq!(eng2.resting_orders(), 0);
    assert!(r2.events.iter().any(|e| matches!(e, EngineEvent::OrderCancelled { order_id: 1, reason: CancelReason::StpCancelOldest, .. })));
    eng2.verify_invariants().unwrap();

    // CancelBoth removes both orders
    let mut eng3 = setup_engine(FeeSchedule::default());
    eng3.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelBoth));
    let r3 = eng3.submit_order(make_order(2, 1, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelBoth));
    assert_eq!(r3.filled_qty, 0);
    assert_eq!(eng3.resting_orders(), 0);
    let cancel_count = r3.events.iter().filter(|e| matches!(e, EngineEvent::OrderCancelled { reason: CancelReason::StpCancelBoth, .. })).count();
    assert_eq!(cancel_count, 2);
    eng3.verify_invariants().unwrap();
}

#[test]
fn maker_rebate_taker_fee_exact_double_entry_conservation() {
    // Maker gets -2 bps rebate; taker pays +5 bps fee; net pool = +3 bps.
    let fees = FeeSchedule::new(-2, 5).unwrap();
    let mut eng = setup_engine(fees);

    // Account 1 rests Buy 10 @ 10_000 ($100.00) -> reserves 10 * 10_000 * 10_005
    let init_1 = eng.account_balance(1).unwrap().free_cash;
    let init_2 = eng.account_balance(2).unwrap().free_cash;

    eng.submit_order(make_order(1, 1, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest));
    let rep = eng.submit_order(make_order(2, 2, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 9_950, 10, StpPolicy::CancelNewest));
    assert_eq!(rep.filled_qty, 10);

    let notional_ticks: i128 = 10 * 10_000;
    let expected_maker_fee = notional_ticks * (-2);
    let expected_taker_fee = notional_ticks * 5;
    assert_eq!(rep.fills[0].maker_fee, expected_maker_fee);
    assert_eq!(rep.fills[0].taker_fee, expected_taker_fee);
    assert_eq!(eng.exchange_fee_pool(), expected_maker_fee + expected_taker_fee);

    let after_1 = eng.account_balance(1).unwrap();
    let after_2 = eng.account_balance(2).unwrap();
    assert_eq!(after_1.reserved_cash, 0);
    assert_eq!(after_1.free_cash, init_1 - notional_ticks * CASH_SCALE - expected_maker_fee);
    assert_eq!(after_2.free_cash, init_2 + notional_ticks * CASH_SCALE - expected_taker_fee);
    assert_eq!(after_1.free_shares, 1_010);
    assert_eq!(after_2.free_shares, 990);
    eng.verify_invariants().unwrap();
}

#[test]
fn unauthorized_cancel_and_overflow_rejection() {
    let mut eng = setup_engine(FeeSchedule::default());
    eng.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_000, 10, StpPolicy::CancelNewest));

    // Account 2 cannot cancel Account 1's order
    let err = eng.cancel_order(CancelRequest { order_id: 1, account_id: 2, timestamp_ns: 999 });
    assert_eq!(err, Err(RejectReason::NotOrderOwner));
    assert_eq!(eng.resting_orders(), 1);

    // Duplicate order_id rejected
    let dup = eng.submit_order(make_order(1, 2, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 9_900, 1, StpPolicy::CancelNewest));
    assert_eq!(dup.reject_reason, Some(RejectReason::DuplicateOrderId));

    // Extreme price/qty rejected gracefully without panic
    let ovf = eng.submit_order(make_order(99, 2, Side::Bid, OrderType::Limit, TimeInForce::Gtc, i64::MAX, i64::MAX, StpPolicy::CancelNewest));
    assert_eq!(ovf.reject_reason, Some(RejectReason::ArithmeticOverflow));
    eng.verify_invariants().unwrap();
}

#[test]
fn wal_roundtrip_replay_and_corruption_detection() {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let wal_path = std::env::temp_dir().join(format!("quant_engine_test_{nanos}.wal"));
    let fees = FeeSchedule::new(-1, 4).unwrap();

    let live_hash = {
        let mut eng = MatchingEngine::with_wal(fees, &wal_path).unwrap();
        let cash = dollars_to_cash(100_000).unwrap();
        for a in 1..=3 {
            eng.create_account(a, cash, 500).unwrap();
        }
        eng.submit_order(make_order(1, 1, Side::Ask, OrderType::Limit, TimeInForce::Gtc, 10_010, 20, StpPolicy::CancelOldest));
        eng.submit_order(make_order(2, 2, Side::Bid, OrderType::Limit, TimeInForce::Gtc, 10_000, 15, StpPolicy::CancelOldest));
        eng.submit_order(make_order(3, 3, Side::Bid, OrderType::Market, TimeInForce::Ioc, 0, 12, StpPolicy::CancelOldest));
        eng.cancel_order(CancelRequest { order_id: 2, account_id: 2, timestamp_ns: 500 }).unwrap();
        eng.verify_invariants().unwrap();
        eng.flush_wal().unwrap();
        eng.state_hash()
    };

    let replayed = MatchingEngine::replay_wal_file(&wal_path, fees).unwrap();
    replayed.verify_invariants().unwrap();
    assert_eq!(replayed.state_hash(), live_hash);

    // Flip 1 byte in WAL payload -> CRC must detect corruption
    let mut bytes = fs::read(&wal_path).unwrap();
    let flip_idx = bytes.len() - 6;
    bytes[flip_idx] ^= 0x01;
    fs::write(&wal_path, &bytes).unwrap();
    assert!(MatchingEngine::replay_wal_file(&wal_path, fees).is_err());

    let _ = fs::remove_file(&wal_path);
}