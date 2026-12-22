from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.bots.registry import BOT_TIERS
from app.core.config import (
    AMBER,
    BG_BAR,
    BG_PANEL,
    BG_ROOT,
    BORDER_STRONG,
    BORDER_SUBTLE,
    BOT_MAX_POSITION,
    CRIMSON,
    CRIMSON_SOFT,
    CYAN,
    EMERALD,
    EMERALD_SOFT,
    GOLD_WARN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    VIOLET,
    mono_font,
)
from app.core.live_feed import LiveFeedWorker
from app.core.metrics import format_sim_time
from app.core.worker import SimulationWorker
from app.ui.arena_dialog import ArenaDialog
from app.ui.live_lab_dialog import LiveLabDialog
from app.ui.widgets import (
    CandlePanel,
    DecisionTracePanel,
    DepthPanel,
    LatencyHistPanel,
    OrderBookLadderPanel,
    PnLPanel,
    TradeTapePanel,
)


def _btn_style(fg: str, bg: str = "#111926", border: Optional[str] = None, hover: str = "#1A2638") -> str:
    bcol = border or fg
    return f"""
        QPushButton {{
            color: {fg};
            background-color: {bg};
            border: 1px solid {bcol};
            border-radius: 4px;
            padding: 4px 8px;
            font-family: "Cascadia Mono", "Consolas", monospace;
            font-size: 11px;
            font-weight: 700;
        }}
        QPushButton:hover {{ background-color: {hover}; }}
        QPushButton:pressed {{ background-color: {bcol}; color: #070A0F; }}
        QPushButton:disabled {{ color: #475569; background-color: #0B1017; border-color: #1E293B; }}
    """


def _combo_style(fg: str, bg: str, border: str, bold: bool = True) -> str:
    weight = "700" if bold else "400"
    return f"""
        QComboBox {{
            color: {fg};
            background-color: {bg};
            border: 1px solid {border};
            border-radius: 4px;
            padding: 3px 6px;
            font-family: "Cascadia Mono", "Consolas", monospace;
            font-size: 11px;
            font-weight: {weight};
        }}
        QComboBox QAbstractItemView {{
            color: {TEXT_PRIMARY};
            background-color: #0D1219;
            border: 1px solid {BORDER_STRONG};
            selection-background-color: #1F324D;
            selection-color: #FFFFFF;
            outline: 0px;
        }}
        QComboBox QAbstractItemView::item {{
            color: {TEXT_PRIMARY};
            padding: 4px 8px;
            min-height: 20px;
        }}
    """


class QuantExchangeWindow(QMainWindow):
    """Institutional dark HUD for Quant Exchange AI (Phases 1–6)."""

    def __init__(self, wal_path: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("Quant Exchange AI  ·  Rust CLOB + ONNX AI + Live Lab (A+B)")
        self.resize(1480, 860)
        self.setMinimumSize(1200, 720)
        self.setStyleSheet(f"QMainWindow, QWidget#root {{ background-color: {BG_ROOT}; }}")

        if wal_path is None:
            wal_path = str(Path("logs") / "live_session.wal")
        self._wal_path = wal_path
        self._replay_mode = False
        self._last_toxic_side = "ask"
        self._feed_mode = "sim"
        self._bot_tier = "onnx_ai"
        self._arena_dialog: Optional[ArenaDialog] = None
        self._live_lab_dialog: Optional[LiveLabDialog] = None

        self.worker: Union[SimulationWorker, LiveFeedWorker] = SimulationWorker(
            wal_path=self._wal_path, bot_tier=self._bot_tier
        )
        self._build_ui()
        self._bind_worker(self.worker)
        self._connect_ui_signals()

        init_snap = self.worker.latest_snapshot()
        if init_snap is not None:
            self._apply_snapshot(init_snap)
        self.worker.start()

    def _build_ui(self) -> None:
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 8, 8, 10)
        outer.setSpacing(6)

        top_bar = QWidget()
        top_bar.setFixedHeight(44)
        top_bar.setStyleSheet(
            f"background-color: {BG_BAR}; border: 1px solid {BORDER_SUBTLE}; border-radius: 6px;"
        )
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(10, 4, 10, 4)
        tb.setSpacing(6)

        title = QLabel("QUANT EXCHANGE AI")
        title.setFont(mono_font(10, bold=True))
        title.setStyleSheet(f"color: {CYAN}; border: none;")
        tb.addWidget(title)

        self.cmb_feed = QComboBox()
        self.cmb_feed.addItem("SIM: RUST CLOB", "sim")
        self.cmb_feed.addItem("LIVE: BTCUSDT", "live")
        self.cmb_feed.setStyleSheet(_combo_style(EMERALD, EMERALD_SOFT, EMERALD))
        tb.addWidget(self.cmb_feed)

        tb.addStretch(1)

        self.lbl_ops = self._make_pill("OPS/S ---", TEXT_PRIMARY, BG_PANEL, BORDER_STRONG)
        self.lbl_lat = self._make_pill("p50 -- / p99 -- µs", EMERALD, BG_PANEL, BORDER_STRONG)
        self.lbl_ledger = self._make_pill("LEDGER: OK", EMERALD, EMERALD_SOFT, EMERALD)
        self.lbl_risk = self._make_pill("RISK: PASS", EMERALD, EMERALD_SOFT, EMERALD)
        for lbl in (self.lbl_ops, self.lbl_lat, self.lbl_ledger, self.lbl_risk):
            tb.addWidget(lbl)

        tb.addStretch(1)

        self.btn_play = QPushButton("PAUSE")
        self.btn_play.setStyleSheet(_btn_style(TEXT_PRIMARY, "#131C2B", BORDER_STRONG))
        self.btn_play.setFixedWidth(68)
        tb.addWidget(self.btn_play)

        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["0.5x", "1x", "2x", "4x", "10x"])
        self.cmb_speed.setCurrentText("1x")
        self.cmb_speed.setStyleSheet(_combo_style(TEXT_PRIMARY, "#131C2B", BORDER_STRONG, bold=False))
        tb.addWidget(self.cmb_speed)

        self.cmb_bot = QComboBox()
        for key, label in BOT_TIERS:
            self.cmb_bot.addItem(label, key)
        self.cmb_bot.setStyleSheet(_combo_style(CYAN, "#0F2233", CYAN))
        tb.addWidget(self.cmb_bot)

        self.btn_reset = QPushButton("RESET")
        self.btn_reset.setStyleSheet(_btn_style(TEXT_MUTED, "#111926", BORDER_STRONG))
        self.btn_arena = QPushButton("ARENA")
        self.btn_arena.setStyleSheet(_btn_style(VIOLET, "#1F1735", VIOLET))
        self.btn_live_lab = QPushButton("LIVE LAB")
        self.btn_live_lab.setStyleSheet(_btn_style(EMERALD, "#0D241C", EMERALD))
        self.btn_wal = QPushButton("WAL")
        self.btn_wal.setStyleSheet(_btn_style(CYAN, "#0F2233", CYAN))
        self.btn_snap = QPushButton("SNAP")
        self.btn_snap.setStyleSheet(_btn_style(AMBER, "#2A1F0C", AMBER))
        for b in (self.btn_reset, self.btn_arena, self.btn_live_lab, self.btn_wal, self.btn_snap):
            tb.addWidget(b)

        outer.addWidget(top_bar)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.candle_panel = CandlePanel()
        self.ladder_panel = OrderBookLadderPanel()
        self.tape_panel = TradeTapePanel()
        row1.addWidget(self.candle_panel, stretch=50)
        row1.addWidget(self.ladder_panel, stretch=29)
        row1.addWidget(self.tape_panel, stretch=21)
        outer.addLayout(row1, stretch=58)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.depth_panel = DepthPanel()
        self.pnl_panel = PnLPanel(max_position=BOT_MAX_POSITION)

        right_col = QVBoxLayout()
        right_col.setSpacing(6)
        self.lat_panel = LatencyHistPanel()
        self.trace_panel = DecisionTracePanel()
        right_col.addWidget(self.lat_panel, stretch=45)
        right_col.addWidget(self.trace_panel, stretch=55)

        row2.addWidget(self.depth_panel, stretch=35)
        row2.addWidget(self.pnl_panel, stretch=35)
        row2.addLayout(right_col, stretch=30)
        outer.addLayout(row2, stretch=42)

        bot_bar = QWidget()
        bot_bar.setFixedHeight(50)
        bot_bar.setStyleSheet(
            f"background-color: {BG_BAR}; border: 1px solid {BORDER_SUBTLE}; border-radius: 6px;"
        )
        bb = QHBoxLayout(bot_bar)
        bb.setContentsMargins(10, 4, 10, 4)
        bb.setSpacing(6)

        cl = QLabel("CHAOS LAB")
        cl.setFont(mono_font(8, bold=True))
        cl.setStyleSheet(f"color: {CRIMSON}; border: none;")
        bb.addWidget(cl)

        self.btn_flash = QPushButton("FLASH CRASH")
        self.btn_flash.setStyleSheet(_btn_style(CRIMSON, CRIMSON_SOFT, CRIMSON))
        self.btn_wbuy = QPushButton("WHALE BUY")
        self.btn_wbuy.setStyleSheet(_btn_style(EMERALD, "#0D241C", EMERALD))
        self.btn_wsell = QPushButton("WHALE SELL")
        self.btn_wsell.setStyleSheet(_btn_style(CRIMSON, "#2A1219", CRIMSON))
        self.btn_toxic = QPushButton("TOXIC FLOW")
        self.btn_toxic.setStyleSheet(_btn_style(GOLD_WARN, "#2B200B", GOLD_WARN))
        self.btn_lat = QPushButton("LAT +120ms")
        self.btn_lat.setStyleSheet(_btn_style(VIOLET, "#1F1735", VIOLET))
        self.btn_spread = QPushButton("SPREAD SHOCK")
        self.btn_spread.setStyleSheet(_btn_style(AMBER, "#2A1D0B", AMBER))
        self.btn_kill = QPushButton("KILL SWITCH")
        self.btn_kill.setStyleSheet(_btn_style("#FFFFFF", "#B91C1C", CRIMSON, "#DC2626"))
        self._sim_only_buttons = (
            self.btn_flash,
            self.btn_wbuy,
            self.btn_wsell,
            self.btn_toxic,
            self.btn_lat,
            self.btn_spread,
        )
        for b in (*self._sim_only_buttons, self.btn_kill):
            bb.addWidget(b)

        bb.addSpacing(8)
        self.lbl_replay = QLabel("● LIVE")
        self.lbl_replay.setFont(mono_font(8, bold=True))
        self.lbl_replay.setStyleSheet(f"color: {EMERALD}; border: none;")
        self.lbl_replay.setFixedWidth(92)
        bb.addWidget(self.lbl_replay)

        self.slider_replay = QSlider(Qt.Orientation.Horizontal)
        self.slider_replay.setRange(0, 0)
        self.slider_replay.setMinimumWidth(120)
        self.slider_replay.setStyleSheet(
            f"""
            QSlider::groove:horizontal {{ height: 4px; background: {BORDER_STRONG}; border-radius: 2px; }}
            QSlider::sub-page:horizontal {{ background: {CYAN}; border-radius: 2px; }}
            QSlider::handle:horizontal {{
                background: {TEXT_PRIMARY}; border: 1px solid {CYAN};
                width: 10px; margin: -4px 0; border-radius: 5px;
            }}
            """
        )
        bb.addWidget(self.slider_replay, stretch=1)

        self.btn_go_live = QPushButton("LIVE")
        self.btn_go_live.setStyleSheet(_btn_style(EMERALD, EMERALD_SOFT, EMERALD))
        self.btn_go_live.setFixedWidth(50)
        bb.addWidget(self.btn_go_live)

        outer.addWidget(bot_bar)

        self.lbl_toast = QLabel(
            "Ready — switch FEED to LIVE: BTCUSDT & open LIVE LAB for Recorder/Scorecard (A) + Binance/Bybit Demo Exec (B)"
        )
        self.lbl_toast.setFont(mono_font(8, demi=True))
        self.lbl_toast.setMinimumHeight(20)
        self.lbl_toast.setStyleSheet(f"color: {TEXT_MUTED}; padding: 2px 4px;")
        outer.addWidget(self.lbl_toast)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(
            lambda: self.lbl_toast.setStyleSheet(f"color: {TEXT_MUTED}; padding: 2px 4px;")
        )

    @staticmethod
    def _make_pill(text: str, fg: str, bg: str, border: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(mono_font(8, bold=True))
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {border};"
            "border-radius: 4px; padding: 3px 8px;"
        )
        return lbl

    def _bind_worker(self, w: Union[SimulationWorker, LiveFeedWorker]) -> None:
        w.snapshot_ready.connect(self._on_worker_snapshot)
        w.status_message.connect(self._show_toast)
        w.replay_count_changed.connect(self._on_replay_count)

    def _unbind_worker(self, w: Union[SimulationWorker, LiveFeedWorker]) -> None:
        try:
            w.snapshot_ready.disconnect(self._on_worker_snapshot)
            w.status_message.disconnect(self._show_toast)
            w.replay_count_changed.disconnect(self._on_replay_count)
        except Exception:
            pass

    def _connect_ui_signals(self) -> None:
        self.cmb_feed.currentIndexChanged.connect(self._on_feed_changed)
        self.btn_play.clicked.connect(self._toggle_play)
        self.cmb_speed.currentTextChanged.connect(self._on_speed_changed)
        self.cmb_bot.currentIndexChanged.connect(self._on_bot_changed)
        self.btn_arena.clicked.connect(self._open_arena)
        self.btn_live_lab.clicked.connect(self._open_live_lab)
        self.btn_reset.clicked.connect(self._on_reset)
        self.btn_wal.clicked.connect(lambda: self.worker.send_command("verify_wal"))
        self.btn_snap.clicked.connect(self._save_snapshot_png)

        self.btn_flash.clicked.connect(lambda: self.worker.send_command("flash_crash"))
        self.btn_wbuy.clicked.connect(lambda: self.worker.send_command("whale_buy"))
        self.btn_wsell.clicked.connect(lambda: self.worker.send_command("whale_sell"))
        self.btn_toxic.clicked.connect(self._on_toxic_flow)
        self.btn_lat.clicked.connect(lambda: self.worker.send_command("latency_spike"))
        self.btn_spread.clicked.connect(lambda: self.worker.send_command("spread_shock"))
        self.btn_kill.clicked.connect(self._on_kill_or_reset_halt)

        self.slider_replay.sliderMoved.connect(self._on_replay_scrub)
        self.btn_go_live.clicked.connect(self._exit_replay)

        shortcut_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        shortcut_space.activated.connect(self._toggle_play)

    def _on_feed_changed(self, idx: int) -> None:
        mode = str(self.cmb_feed.itemData(idx) or "sim")
        if mode == self._feed_mode:
            return
        self._unbind_worker(self.worker)
        self.worker.stop()
        self._feed_mode = mode
        self._replay_mode = False
        self.lbl_replay.setText("● LIVE")
        self.lbl_replay.setStyleSheet(f"color: {EMERALD}; border: none;")

        is_sim = mode == "sim"
        for b in (*self._sim_only_buttons, self.btn_wal, self.cmb_speed):
            b.setEnabled(is_sim)
            b.setToolTip("" if is_sim else "Available in SIM: RUST CLOB mode")

        if is_sim:
            self.cmb_feed.setStyleSheet(_combo_style(EMERALD, EMERALD_SOFT, EMERALD))
            self.worker = SimulationWorker(wal_path=self._wal_path, bot_tier=self._bot_tier)
            self._show_toast("Switched -> SIM: RUST CLOB (deterministic local engine)", EMERALD)
        else:
            self.cmb_feed.setStyleSheet(_combo_style(AMBER, "#2D210B", AMBER))
            self.worker = LiveFeedWorker(bot_tier=self._bot_tier)
            self._show_toast("Switched -> LIVE BTCUSDT (open LIVE LAB for Recorder + Demo API)", AMBER)

        self._bind_worker(self.worker)
        snap = self.worker.latest_snapshot()
        if snap is not None:
            self._apply_snapshot(snap)
        self.worker.start()

    def _on_bot_changed(self, idx: int) -> None:
        self._bot_tier = str(self.cmb_bot.itemData(idx) or "onnx_ai")
        self._replay_mode = False
        self.lbl_replay.setText("● LIVE")
        self.lbl_replay.setStyleSheet(f"color: {EMERALD}; border: none;")
        self.worker.send_command("set_bot_tier", self._bot_tier)

    def _open_arena(self) -> None:
        if self._arena_dialog is None:
            self._arena_dialog = ArenaDialog(self)
        self._arena_dialog.show()
        self._arena_dialog.raise_()
        self._arena_dialog.activateWindow()

    def _open_live_lab(self) -> None:
        if self._live_lab_dialog is None:
            self._live_lab_dialog = LiveLabDialog(
                lambda: self.worker if isinstance(self.worker, LiveFeedWorker) else None,
                self,
                on_switch_live=lambda: self.cmb_feed.setCurrentIndex(self.cmb_feed.findData("live")),
            )
        self._live_lab_dialog.show()
        self._live_lab_dialog.raise_()
        self._live_lab_dialog.activateWindow()

    def _show_toast(self, message: str, color_hex: str) -> None:
        self.lbl_toast.setText(message)
        self.lbl_toast.setStyleSheet(f"color: {color_hex}; padding: 2px 4px;")
        self._toast_timer.start(4500)

    def _toggle_play(self) -> None:
        if self._replay_mode:
            self._exit_replay()
        self.worker.send_command("toggle_running")

    def _on_speed_changed(self, text: str) -> None:
        try:
            spd = float(text.rstrip("x"))
        except ValueError:
            spd = 1.0
        self.worker.send_command("set_speed", spd)

    def _on_reset(self) -> None:
        self._replay_mode = False
        self.lbl_replay.setText("● LIVE")
        self.lbl_replay.setStyleSheet(f"color: {EMERALD}; border: none;")
        self.worker.send_command("reset")

    def _on_toxic_flow(self) -> None:
        self._last_toxic_side = "bid" if self._last_toxic_side == "ask" else "ask"
        self.worker.send_command("toxic_flow", self._last_toxic_side)

    def _on_kill_or_reset_halt(self) -> None:
        snap = self.worker.latest_snapshot() or {}
        rk = snap.get("risk") or {}
        if rk.get("status") == "HALT":
            self.worker.send_command("reset_halt")
        else:
            self.worker.send_command("kill_switch")

    def _on_replay_count(self, count: int) -> None:
        max_idx = max(0, count - 1)
        self.slider_replay.blockSignals(True)
        self.slider_replay.setMaximum(max_idx)
        if not self._replay_mode:
            self.slider_replay.setValue(max_idx)
        self.slider_replay.blockSignals(False)

    def _on_replay_scrub(self, index: int) -> None:
        frame = self.worker.replay_frame(index)
        if frame is None:
            return
        self._replay_mode = True
        ts = format_sim_time(int(frame["now_ns"]))
        self.lbl_replay.setText(f"◄ {ts}")
        self.lbl_replay.setStyleSheet(f"color: {AMBER}; border: none;")
        self._apply_snapshot(frame)

    def _exit_replay(self) -> None:
        self._replay_mode = False
        self.lbl_replay.setText("● LIVE")
        self.lbl_replay.setStyleSheet(f"color: {EMERALD}; border: none;")
        snap = self.worker.latest_snapshot()
        if snap is not None:
            self._apply_snapshot(snap)

    def _on_worker_snapshot(self) -> None:
        if self._replay_mode:
            return
        snap = self.worker.latest_snapshot()
        if snap is not None:
            self._apply_snapshot(snap)

    def _apply_snapshot(self, snap: dict) -> None:
        for panel in (
            self.candle_panel,
            self.ladder_panel,
            self.tape_panel,
            self.depth_panel,
            self.pnl_panel,
            self.lat_panel,
            self.trace_panel,
        ):
            panel.set_snapshot(snap)

        lat = snap.get("latency") or {}
        ops = float(lat.get("engine_ops_per_sec") or 0.0)
        p50 = float(lat.get("p50_us") or 0.0)
        p99 = float(lat.get("p99_us") or 0.0)
        is_live = snap.get("feed_mode") == "live"
        if is_live:
            self.lbl_ops.setText(f"MSG/S {ops:.1f}")
            src = str(snap.get("feed_source") or "LIVE")
            demo_on = bool((snap.get("demo_exec") or {}).get("enabled"))
            rec_on = bool((snap.get("research") or {}).get("recording"))
            tag = "DEMO" if demo_on else ("REC" if rec_on else "PAPER")
            p_col = EMERALD if demo_on else (CRIMSON if rec_on else AMBER)
            p_bg = EMERALD_SOFT if demo_on else (CRIMSON_SOFT if rec_on else "#2D210B")
            self.lbl_ledger.setText(f"{src} · {tag}")
            self.lbl_ledger.setStyleSheet(
                f"color: {p_col}; background-color: {p_bg}; border: 1px solid {p_col};"
                "border-radius: 4px; padding: 3px 8px;"
            )
        else:
            self.lbl_ops.setText(f"OPS/S {ops / 1000.0:.0f}K" if ops >= 1000 else f"OPS/S {ops:.0f}")
            inv_ok = bool(snap.get("invariants_ok", False))
            self.lbl_ledger.setText("LEDGER: OK" if inv_ok else "LEDGER: ERR")
            self.lbl_ledger.setStyleSheet(
                f"color: {EMERALD if inv_ok else CRIMSON}; "
                f"background-color: {EMERALD_SOFT if inv_ok else CRIMSON_SOFT}; "
                f"border: 1px solid {EMERALD if inv_ok else CRIMSON}; border-radius: 4px; padding: 3px 8px;"
            )
        self.lbl_lat.setText(f"p50 {p50:.1f} / p99 {p99:.1f} µs")

        rk = snap.get("risk") or {}
        status = str(rk.get("status") or "PASS")
        if status == "HALT":
            fg, bg = CRIMSON, CRIMSON_SOFT
            self.btn_kill.setText("RESET HALT")
            self.btn_kill.setStyleSheet(_btn_style(EMERALD, EMERALD_SOFT, EMERALD))
        elif status == "WARN":
            fg, bg = GOLD_WARN, "#33230A"
            self.btn_kill.setText("KILL SWITCH")
            self.btn_kill.setStyleSheet(_btn_style("#FFFFFF", "#B91C1C", CRIMSON, "#DC2626"))
        else:
            fg, bg = EMERALD, EMERALD_SOFT
            self.btn_kill.setText("KILL SWITCH")
            self.btn_kill.setStyleSheet(_btn_style("#FFFFFF", "#B91C1C", CRIMSON, "#DC2626"))

        self.lbl_risk.setText(f"RISK: {status}")
        self.lbl_risk.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {fg};"
            "border-radius: 4px; padding: 3px 8px;"
        )

        running = bool(snap.get("sim_running", True))
        self.btn_play.setText("PAUSE" if running else "PLAY")

    def _save_snapshot_png(self) -> Path:
        out_dir = Path("snapshots")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"hud_{stamp}.png"
        self.grab().save(str(out_path))
        self._show_toast(f"Snapshot saved -> {out_path}", AMBER)
        return out_path

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._arena_dialog is not None:
            self._arena_dialog.close()
        if self._live_lab_dialog is not None:
            self._live_lab_dialog.close()
        self.worker.stop()
        super().closeEvent(event)