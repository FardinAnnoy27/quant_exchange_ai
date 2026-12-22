import os
from pathlib import Path

import numpy as np
import quant_engine

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from app.bots.features import N_FEATURES, FeatureExtractor
from app.bots.onnx_ai_mm import OnnxAiMM
from app.bots.registry import create_bot
from app.core.arena import run_arena
from app.ui.main_window import QuantExchangeWindow


def test_feature_extractor_strict_zero_leakage():
    ext = FeatureExtractor()
    view = {
        "timestamp_ns": 1_000_000_000,
        "bids": [(10000, 30, 1), (9999, 40, 2), (9998, 50, 2)],
        "asks": [(10002, 20, 1), (10003, 35, 2), (10004, 45, 2)],
    }
    tape = [
        {"seq_id": 1, "timestamp_ns": 900_000_000, "qty": 10, "taker_side": "bid"},
        # Future trade must be ignored!
        {"seq_id": 2, "timestamp_ns": 1_500_000_000, "qty": 999, "taker_side": "ask"},
    ]
    vec = ext.extract(view, tape)
    assert vec is not None
    assert vec.shape == (N_FEATURES,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    # Only the buy print (10) at ts=900ms should enter TFI -> +1.0
    assert abs(float(vec[7]) - 1.0) < 1e-5


def test_all_three_tiers_run_and_preserve_invariants():
    model_path = Path("models") / "obi_alpha.onnx"
    assert model_path.exists(), "Expected trained models/obi_alpha.onnx"

    for tier in ("naive", "avellaneda_stoikov", "onnx_ai"):
        sim = quant_engine.MarketSimulator(seed=4242, maker_fee_bps=-1, taker_fee_bps=3)
        sim.register_bot(account_id=100, initial_cash_dollars=100_000.0, initial_shares=500)
        bot = create_bot(tier, model_path=model_path)
        if isinstance(bot, OnnxAiMM):
            assert bot.model_loaded is True
        for _ in range(18):
            sim.step(50)
            hud = sim.hud_snapshot(bot_id=100, depth=12, tape_limit=64, candle_limit=1, history_limit=1)
            telem = bot.on_step(sim, hud)
            assert "note" in telem
        sim.verify_invariants()


def test_arena_is_deterministic_across_runs():
    r1 = run_arena(scenario="normal", duration_ms=4_000, model_path=Path("models") / "obi_alpha.onnx")
    r2 = run_arena(scenario="normal", duration_ms=4_000, model_path=Path("models") / "obi_alpha.onnx")
    for tier in ("naive", "avellaneda_stoikov", "onnx_ai"):
        assert r1["results"][tier]["net_pnl"] == r2["results"][tier]["net_pnl"]
        assert r1["results"][tier]["fills"] == r2["results"][tier]["fills"]


def test_hud_bot_selector_and_arena_dialog_offscreen():
    app = QApplication.instance() or QApplication([])
    win = QuantExchangeWindow(wal_path=None)
    win.show()
    win.worker.send_command("set_running", False)
    assert win.cmb_bot.count() == 3
    pix = win.grab()
    assert not pix.isNull()
    win.close()
    app.processEvents()

def test_zero_beta_pnl_invariant():
    """Passive bot holding initial_shares=500 must show exact $0.00 PnL through a flash crash."""
    sim = quant_engine.MarketSimulator(seed=777, maker_fee_bps=-1, taker_fee_bps=3)
    sim.register_bot(account_id=100, initial_cash_dollars=100_000.0, initial_shares=500)
    sim.step(100)
    sim.inject_flash_crash(drop_ticks=85, sweep_qty=480)
    for _ in range(20):
        sim.step(50)
    hud = sim.hud_snapshot(bot_id=100, depth=5, tape_limit=5, candle_limit=1, history_limit=50)
    bs = hud["bot_stats"]
    assert bs["position"] == 0
    assert abs(float(bs["net_pnl_dollars"])) < 1e-6, f"Beta leak in net_pnl: {bs['net_pnl_dollars']}"
    assert all(abs(float(pt[1])) < 1e-6 for pt in bs["equity_history"]), "Beta leak in equity_history"