import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from app.ui.main_window import QuantExchangeWindow


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_hud_renders_chaos_replay_and_wal_parity():
    app = _get_app()
    with tempfile.TemporaryDirectory() as tmp:
        wal_path = str(Path(tmp) / "test_hud.wal")
        win = QuantExchangeWindow(wal_path=wal_path)
        win.show()
        win.worker.send_command("set_running", False)

        # Advance several deterministic steps while bot quotes
        for _ in range(12):
            win.worker.send_command("step_once", 50)
        app.processEvents()

        # Trigger Chaos Lab events
        win.btn_flash.click()
        win.btn_lat.click()
        win.btn_spread.click()
        for _ in range(8):
            win.worker.send_command("step_once", 50)
        app.processEvents()

        # Wait briefly for queued steps to drain
        import time
        deadline = time.time() + 3.0
        while time.time() < deadline and win.worker.replay_count() < 15:
            app.processEvents()
            time.sleep(0.02)

        snap = win.worker.latest_snapshot()
        assert snap is not None
        assert snap["invariants_ok"] is True
        assert snap["latency"]["sample_count"] > 0
        assert len(snap["candles"]) >= 1

        # Render full window offscreen and save PNG check
        pix = win.grab()
        assert not pix.isNull()
        assert pix.width() >= 1180 and pix.height() >= 720

        # Test WAL verification button
        toasts = []
        win.worker.status_message.connect(lambda m, c: toasts.append((m, c)))
        win.btn_wal.click()
        deadline = time.time() + 3.0
        while time.time() < deadline and not any("WAL REPLAY MATCH" in m for m, _ in toasts):
            app.processEvents()
            time.sleep(0.02)
        assert any("WAL REPLAY MATCH" in m for m, _ in toasts), f"Missing WAL match in {toasts}"

        # Test Kill Switch -> HALT -> Reset -> PASS
        win.btn_kill.click()
        deadline = time.time() + 2.0
        while time.time() < deadline and (win.worker.latest_snapshot() or {}).get("risk", {}).get("status") != "HALT":
            app.processEvents()
            time.sleep(0.02)
        assert win.worker.latest_snapshot()["risk"]["status"] == "HALT"
        assert len(win.worker.latest_snapshot()["bot_open_orders"]) == 0

        # Test Replay scrubber rewinds cleanly
        win._on_replay_scrub(0)
        assert win._replay_mode is True
        win._exit_replay()
        assert win._replay_mode is False

        win.close()
        app.processEvents()