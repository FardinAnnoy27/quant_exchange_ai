import csv
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from app.bots.features import FEATURE_NAMES
from app.core.demo_brokers import (
    BinanceSpotDemoClient,
    BybitV5DemoClient,
    DemoBrokerAdapter,
    format_price_tick,
    format_qty_step,
)
from app.core.live_research import LiveDataRecorder, ShadowPredictionTracker
from app.ui.live_lab_dialog import LiveLabDialog
from app.ui.main_window import QuantExchangeWindow
from training.train_live_btc import train_from_dir


def test_recorder_writes_valid_csv(tmp_path: Path):
    rec = LiveDataRecorder(out_dir=tmp_path, flush_every=1)
    fp = rec.start("btcusdt")
    assert fp.exists()
    ok = rec.record_row(1_000_000_000, 9500000, 9500001, [0.1] * len(FEATURE_NAMES))
    assert ok is True
    assert rec.record_row(1_100_000_000, 9500000, 9500001, [float("nan")] * len(FEATURE_NAMES)) is False
    rec.stop()
    rows = list(csv.DictReader(fp.open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["best_bid"] == "9500000"


def test_shadow_prediction_tracker_horizons_and_fees():
    sc = ShadowPredictionTracker(horizons_ms=(500, 2000), dir_threshold=0.05)
    sc.record(1_000_000_000, 10_000.0, 0.20)  # UP call
    sc.update_mid(1_200_000_000, 10_010.0)     # before 500ms -> still pending
    s0 = sc.summary(fee_bps=10.0)
    assert s0["horizons"][0]["evaluated"] == 0
    assert s0["horizons"][0]["pending"] == 1

    sc.update_mid(1_600_000_000, 10_020.0)     # +20 bps hit at 500ms
    s1 = sc.summary(fee_bps=10.0)
    h500 = s1["horizons"][0]
    assert h500["evaluated"] == 1
    assert h500["hits"] == 1
    assert h500["hit_rate_pct"] == 100.0
    assert abs(h500["mean_markout_bps"] - 20.0) < 1e-2
    assert abs(h500["net_after_fee_bps"] - 0.0) < 1e-2  # 20 bps - 2*10 bps RT fee


def test_demo_brokers_allowlist_rounding_and_safety_caps():
    assert format_qty_step(0.001239, "0.00001") == "0.00123"
    assert format_price_tick(9512345, "0.01") == "95123.45"

    # Production domains MUST be refused
    class BadBinance(BinanceSpotDemoClient):
        base_url = "https://api.binance.com"

    with pytest.raises(ValueError, match="non-demo"):
        BadBinance("k", "s")

    # Signatures and notional cap safety
    b = BinanceSpotDemoClient("testkey", "testsec")
    qs = b._sign_query({"symbol": "BTCUSDT"})
    assert "signature=" in qs and "recvWindow=5000" in qs

    by = BybitV5DemoClient("testkey", "testsec")
    hdrs = by._build_headers("category=spot&symbol=BTCUSDT")
    assert hdrs["X-BAPI-SIGN-TYPE"] == "2" and len(hdrs["X-BAPI-SIGN"]) == 64

    adapter = DemoBrokerAdapter(b, order_qty_btc=0.01, max_notional_usd=250.0)
    adapter.connected = True
    adapter.enabled = True
    rej = adapter.bot_submit_order(100, "bid", "limit", "post_only", 9500000, 1, "cancel_newest")
    assert rej["queued"] is False and "NOTIONAL" in str(rej["risk_reject"])


def test_train_live_btc_end_to_end_purged_split(tmp_path: Path):
    rng = np.random.default_rng(123)
    rec_dir = tmp_path / "recs"
    rec = LiveDataRecorder(out_dir=rec_dir, flush_every=100)
    rec.start("btcusdt")
    mid = 9_500_000.0
    prev_sig = 0.0
    for i in range(600):
        ts = (1_000 + i * 250) * 1_000_000
        sig = float(rng.normal(0.0, 1.0))
        mid += prev_sig * 80.0
        prev_sig = sig
        feats = [sig] + rng.normal(0.0, 0.2, size=len(FEATURE_NAMES) - 1).tolist()
        rec.record_row(ts, int(mid - 1), int(mid + 1), feats)
    rec.stop()

    out_onnx = tmp_path / "obi_alpha_btc_live.onnx"
    meta = train_from_dir(rec_dir, out_onnx, horizon_ms=1000, tau_bps=0.05, min_rows=200)
    assert out_onnx.exists()
    assert meta["training_source"] == "real_btcusdt_l2"
    assert meta["onnx_parity_max_abs_diff"] < 1e-3


def test_live_lab_dialog_and_hud_button_offscreen():
    app = QApplication.instance() or QApplication([])
    win = QuantExchangeWindow(wal_path=None)
    win.show()
    win.worker.send_command("set_running", False)
    assert win.btn_live_lab.isEnabled() is True
    dlg = LiveLabDialog(lambda: None, win)
    assert dlg.tabs.count() == 2
    assert dlg.btn_demo_exec.isEnabled() is False
    dlg.close()
    win.close()
    app.processEvents()


def test_live_lab_button_states_and_recorder_cmd(tmp_path: Path, monkeypatch):
    from app.core.live_feed import LiveFeedWorker
    from app.core.live_research import LiveDataRecorder
    import app.ui.live_lab_dialog as lld

    monkeypatch.setattr(lld, "RECORDINGS_DIR", tmp_path)
    app = QApplication.instance() or QApplication([])
    switched = []
    dlg = LiveLabDialog(lambda: None, on_switch_live=lambda: switched.append(True))
    assert dlg.tabs.tabText(0) == "A \u00b7 RECORDER && SCORECARD"
    assert dlg.btn_rec.isEnabled() is False
    assert dlg.cmb_fee.isEnabled() is False
    assert dlg.btn_demo_conn.isEnabled() is False
    assert dlg.btn_train.isEnabled() is False
    assert dlg.tbl_score.item(0, 0).text() == "500 ms"

    dlg.btn_switch_live.click()
    assert switched == [True]
    dlg.close()

    # Verify LiveFeedWorker drains start/stop_recording immediately without waiting for network
    lw = LiveFeedWorker()
    lw._recorder = LiveDataRecorder(out_dir=tmp_path, flush_every=1)
    assert lw.is_recording() is False
    lw.send_command("start_recording")
    lw._drain_commands()
    assert lw.is_recording() is True
    assert bool((lw.latest_snapshot() or {}).get("research", {}).get("recording")) is True
    lw.send_command("stop_recording")
    lw._drain_commands()
    assert lw.is_recording() is False
    assert bool((lw.latest_snapshot() or {}).get("research", {}).get("recording")) is False
    app.processEvents()


def test_step1_quant_hygiene_downsample_elapsed_and_msg_cap(tmp_path: Path):
    import time
    from app.core.live_feed import LivePaperExchange
    from training.train_live_btc import downsample_time_grid

    # 1) Downsampling keeps latest row per 1s bucket
    ts = np.array([100, 400, 900, 1100, 1800, 2200], dtype=np.int64) * 1_000_000
    mid = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    X = np.arange(6, dtype=np.float32).reshape(6, 1)
    ts_d, mid_d, X_d = downsample_time_grid(ts, mid, X, bucket_ms=1000)
    assert len(ts_d) == 3
    assert mid_d.tolist() == [3.0, 5.0, 6.0]
    assert X_d.ravel().tolist() == [2.0, 4.0, 5.0]

    # 2) Recorder preserves final elapsed time after stop()
    rec = LiveDataRecorder(out_dir=tmp_path, flush_every=1)
    rec.start("btcusdt")
    time.sleep(0.05)
    rec.stop()
    assert rec.status()["rec_elapsed_s"] > 0.01

    # 3) Scorecard respects min_record_gap_ms spacing
    sc = ShadowPredictionTracker(horizons_ms=(500,), dir_threshold=0.05, min_record_gap_ms=500)
    sc.record(1_000_000_000, 10_000.0, 0.2)
    sc.record(1_100_000_000, 10_000.0, 0.2)  # inside 500ms -> skipped
    sc.record(1_600_000_000, 10_000.0, 0.2)  # at +600ms -> kept
    assert sc.summary()["dir_calls"] == 2

    # 4) LivePaperExchange MSG/S no longer caps at 200.0
    ex = LivePaperExchange()
    for _ in range(600):
        ex.record_proc_latency_us(12.0)
    assert ex.hud_snapshot("TEST")["latency"]["engine_ops_per_sec"] >= 295.0

    # 5) train_from_dir emits honest majority baseline & class counts
    rng = np.random.default_rng(7)
    rdir = tmp_path / "ds"
    rec2 = LiveDataRecorder(out_dir=rdir, flush_every=100)
    rec2.start("btcusdt")
    m = 9_500_000.0
    prev = 0.0
    for i in range(600):
        t_ns = (1_000 + i * 500) * 1_000_000  # 300s total -> 300 1s buckets
        sig = float(rng.normal(0.0, 1.0))
        m += prev * 180.0
        prev = sig
        feats = [sig] + rng.normal(0.0, 0.2, size=len(FEATURE_NAMES) - 1).tolist()
        rec2.record_row(t_ns, int(m - 1), int(m + 1), feats)
    rec2.stop()
    meta = train_from_dir(rdir, tmp_path / "m.onnx", horizon_ms=2000, tau_bps=0.2, min_rows=200, resample_ms=1000)
    assert meta["resample_ms"] == 1000
    assert "test_maj_share" in meta["majority_baseline"]
    assert "edge_vs_maj" in meta["test_metrics"]
    assert sum(meta["class_counts"]["test"]) == meta["test_rows"]
