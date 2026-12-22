import tempfile
from pathlib import Path

import quant_engine


def test_simulator_end_to_end_risk_latency_chaos_and_wal():
    with tempfile.TemporaryDirectory() as tmp:
        wal_path = str(Path(tmp) / "sim.wal")
        sim = quant_engine.MarketSimulator(
            seed=1234, maker_fee_bps=-1, taker_fee_bps=3, wal_path=wal_path
        )
        sim.register_bot(
            account_id=100,
            initial_cash_dollars=100_000.0,
            initial_shares=500,
            submit_latency_ms=20,
            cancel_latency_ms=10,
            market_data_delay_ms=20,
            max_order_qty=50,
            max_position_abs=100,
            max_price_collar_bps=300,
            max_orders_per_sec=20,
            max_drawdown_dollars=2_000.0,
        )

        # Warm up 200ms
        st = sim.step(200)
        assert st["best_bid"] is not None and st["best_ask"] is not None
        assert st["best_ask"] > st["best_bid"]

        # Risk gate blocks fat-finger order immediately
        ff = sim.bot_submit_order(100, "bid", "limit", "gtc", st["best_bid"] + 1500, 5)
        assert not ff["queued"]
        assert ff["risk_reject"] == "FAT_FINGER_COLLAR"

        # Valid passive quotes enter wire latency queue
        b = sim.bot_submit_order(100, "bid", "limit", "post_only", st["best_bid"], 8)
        a = sim.bot_submit_order(100, "ask", "limit", "post_only", st["best_ask"], 8)
        assert b["queued"] and a["queued"]

        # Step 100ms so orders land & market moves
        sim.step(100)
        hud = sim.hud_snapshot(bot_id=100, depth=10, tape_limit=20, candle_limit=20, history_limit=50)
        assert hud["invariants_ok"] is True
        assert hud["latency"]["sample_count"] > 0
        assert hud["latency"]["engine_ops_per_sec"] > 0
        assert len(hud["candles"]) >= 1
        assert hud["risk"]["status"] in ("PASS", "WARN")

        # Chaos Lab injectors visibly react
        mid_before = hud["mid_price"]
        sim.inject_flash_crash(drop_ticks=80, sweep_qty=400)
        sim.inject_latency_spike(extra_ms=100, duration_ms=1000)
        sim.inject_spread_shock(extra_spread_ticks=10, duration_ms=1000)
        sim.step(400)
        hud2 = sim.hud_snapshot(bot_id=100, depth=10, tape_limit=20, candle_limit=20, history_limit=50)
        assert hud2["mid_price"] < mid_before
        assert any("LAT" in c for c in hud2["active_chaos"])
        assert hud2["invariants_ok"] is True

        # Kill-Switch halts and cancels everything cleanly
        sim.trigger_kill_switch(100, "DEMO_TEST")
        hud3 = sim.hud_snapshot(bot_id=100)
        assert hud3["risk"]["status"] == "HALT"
        assert len(hud3["bot_open_orders"]) == 0

        # Reset brings back PASS
        sim.reset_risk_halt(100)
        assert sim.hud_snapshot(bot_id=100)["risk"]["status"] == "PASS"

        sim.verify_invariants()
        sim.flush_wal()
        replayed = quant_engine.MatchingEngine.replay_wal(wal_path, maker_fee_bps=-1, taker_fee_bps=3)
        replayed.verify_invariants()
        assert replayed.state_hash() == sim.state_hash()