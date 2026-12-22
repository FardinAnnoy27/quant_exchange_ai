import tempfile
from pathlib import Path

import pytest
import quant_engine


def test_matching_engine_bridge_end_to_end():
    scale = quant_engine.cash_scale()
    assert scale == 10_000

    with tempfile.TemporaryDirectory() as tmp:
        wal_path = str(Path(tmp) / "session.wal")
        eng = quant_engine.MatchingEngine(maker_fee_bps=-1, taker_fee_bps=3, wal_path=wal_path)
        cash = 100_000 * 100 * scale
        eng.create_account(1, cash, 1_000)
        eng.create_account(2, cash, 1_000)
        eng.create_account(3, cash, 1_000)

        r1 = eng.submit_order(1, 1, "ask", "limit", "gtc", 10_000, 10)
        r2 = eng.submit_order(2, 2, "ask", "limit", "gtc", 10_000, 15)
        assert r1["accepted"] and r1["resting_qty"] == 10
        assert r2["accepted"] and r2["resting_qty"] == 15
        assert eng.queue_position(2) == (10, 1)

        # Post-only crossing rejected
        po = eng.submit_order(3, 3, "bid", "limit", "post_only", 10_000, 5)
        assert not po["accepted"]
        assert po["reject_reason"] == "WOULD_CROSS_POST_ONLY"

        # Buy 12 sweeps order 1 completely + 2 from order 2
        buy = eng.submit_order(4, 3, "bid", "limit", "gtc", 10_010, 12)
        assert buy["accepted"]
        assert buy["filled_qty"] == 12
        assert len(buy["fills"]) == 2
        assert eng.queue_position(2) == (0, 0)

        snap = eng.snapshot(5)
        assert snap["best_ask"] == 10_000
        assert snap["asks"][0] == (10_000, 13, 1)

        eng.verify_invariants()
        eng.flush_wal()

        replayed = quant_engine.MatchingEngine.replay_wal(wal_path, maker_fee_bps=-1, taker_fee_bps=3)
        replayed.verify_invariants()
        assert replayed.state_hash() == eng.state_hash()
        assert replayed.exchange_fee_pool() == eng.exchange_fee_pool()
        assert eng.exchange_fee_pool() == 12 * 10_000 * (-1 + 3)

        # Unauthorized cancel fails safely
        assert not eng.cancel_order(2, 3)
        assert eng.cancel_order(2, 2)
        eng.verify_invariants()


def test_bridge_rejects_bad_arguments():
    eng = quant_engine.MatchingEngine()
    eng.create_account(1, 10_000 * 100 * quant_engine.cash_scale(), 100)
    with pytest.raises(ValueError):
        eng.submit_order(1, 1, "sideways", "limit", "gtc", 10_000, 5)