from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.config import (
    AMBER,
    BG_BAR,
    BG_PANEL,
    BG_ROOT,
    BORDER_STRONG,
    BORDER_SUBTLE,
    CRIMSON,
    CYAN,
    EMERALD,
    GOLD_WARN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    mono_font,
    qcolor,
)
from app.core.demo_brokers import DEMO_VENUES, DemoBrokerAdapter, create_demo_client, load_env_demo_keys
from app.core.live_research import FEE_PRESETS
from training.train_live_btc import train_from_dir

RECORDINGS_DIR = Path("data") / "live_recordings"


def _lab_btn_style(fg: str, bg: str, border: str, hover: str = "#1A2638") -> str:
    return f"""
        QPushButton {{
            background-color: {bg};
            color: {fg};
            border: 1px solid {border};
            border-radius: 4px;
            padding: 5px 11px;
            font-family: "Cascadia Mono", Consolas, monospace;
            font-size: 11px;
            font-weight: 700;
        }}
        QPushButton:hover {{ background-color: {hover}; }}
        QPushButton:pressed {{ background-color: {border}; color: #070A0F; }}
        QPushButton:disabled {{
            background-color: #0B1017;
            color: #475569;
            border: 1px solid #1E293B;
        }}
    """


def _table_style() -> str:
    return f"""
        QTableWidget {{
            background: {BG_PANEL}; color: {TEXT_PRIMARY}; gridline-color: {BORDER_SUBTLE};
            border: 1px solid {BORDER_SUBTLE}; font-family: "Cascadia Mono", Consolas; font-size: 11px;
        }}
        QHeaderView::section {{
            background: {BG_BAR}; color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE};
            padding: 4px; font-weight: 700;
        }}
    """


def _input_style() -> str:
    return f"""
        QLineEdit, QComboBox, QDoubleSpinBox {{
            background: #131C2B; color: {TEXT_PRIMARY}; border: 1px solid {BORDER_STRONG};
            border-radius: 4px; padding: 4px 8px; font-family: "Cascadia Mono", Consolas; font-size: 11px;
        }}
        QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {{
            background: #0B1017; color: #475569; border-color: #1E293B;
        }}
        QComboBox QAbstractItemView {{
            background: #0D1219; color: {TEXT_PRIMARY}; selection-background-color: #1F324D;
            selection-color: #FFFFFF; outline: 0px;
        }}
        QComboBox QAbstractItemView::item {{
            color: {TEXT_PRIMARY}; padding: 4px 8px; min-height: 20px;
        }}
    """


class LiveTrainWorker(QThread):
    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        tau_bps: float = 1.00,
        horizon_ms: int = 2000,
        min_rows: int = 200,
        resample_ms: int = 1000,
    ) -> None:
        super().__init__()
        self._tau_bps = float(tau_bps)
        self._horizon_ms = int(horizon_ms)
        self._min_rows = int(min_rows)
        self._resample_ms = int(resample_ms)

    def run(self) -> None:
        try:
            meta = train_from_dir(
                data_dir=RECORDINGS_DIR,
                out_model=Path("models") / "obi_alpha_btc_live.onnx",
                horizon_ms=self._horizon_ms,
                tau_bps=self._tau_bps,
                min_rows=self._min_rows,
                resample_ms=self._resample_ms,
            )
            self.done.emit(meta)
        except Exception as exc:
            self.failed.emit(str(exc))


class LiveLabDialog(QDialog):
    """Unified Phase 6 Lab: (A) Live Recorder + Scorecard + ONNX Retrain, (B) Demo Exchange Exec."""

    def __init__(
        self,
        get_live_worker: Callable[[], object],
        parent: Optional[QWidget] = None,
        on_switch_live: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._get_live_worker = get_live_worker
        self._on_switch_live = on_switch_live
        self._train_worker: Optional[LiveTrainWorker] = None
        self._broker: Optional[DemoBrokerAdapter] = None
        self._rec_btn_state: Optional[bool] = None
        self._demo_btn_state: Optional[bool] = None

        self.setWindowTitle("Live Lab  ·  (A) Real-Data Research + (B) Exchange Demo Execution")
        self.resize(1020, 640)
        self.setStyleSheet(f"QDialog {{ background-color: {BG_ROOT}; color: {TEXT_PRIMARY}; }}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        banner_row = QHBoxLayout()
        banner_row.setSpacing(8)
        self.lbl_banner = QLabel("SIM mode active — switch to LIVE: BTCUSDT to use Recorder, Scorecard & Demo API.")
        self.lbl_banner.setFont(mono_font(8, bold=True))
        self.lbl_banner.setStyleSheet(
            f"color: {AMBER}; background: #2A1F0C; border: 1px solid {AMBER}; border-radius: 4px; padding: 6px 10px;"
        )
        banner_row.addWidget(self.lbl_banner, stretch=1)

        self.btn_switch_live = QPushButton("SWITCH TO LIVE: BTCUSDT")
        self.btn_switch_live.setStyleSheet(_lab_btn_style("#070A0F", EMERALD, EMERALD, "#34D399"))
        self.btn_switch_live.setVisible(self._on_switch_live is not None)
        self.btn_switch_live.clicked.connect(self._handle_switch_live)
        banner_row.addWidget(self.btn_switch_live)
        lay.addLayout(banner_row)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            f"""
            QTabWidget::pane {{ border: 1px solid {BORDER_SUBTLE}; background: {BG_ROOT}; }}
            QTabBar::tab {{
                background: {BG_BAR}; color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE};
                padding: 7px 14px; font-family: "Cascadia Mono", Consolas; font-weight: 700;
            }}
            QTabBar::tab:selected {{ color: {CYAN}; background: #0F2233; border-bottom-color: {CYAN}; }}
            """
        )
        # Double ampersand prevents Qt from stripping '&' as a mnemonic shortcut
        self.tabs.addTab(self._build_research_tab(), "A · RECORDER && SCORECARD")
        self.tabs.addTab(self._build_demo_tab(), "B · DEMO EXCHANGE EXEC")
        lay.addWidget(self.tabs, stretch=1)

        self._fill_scorecard_placeholders()

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._refresh)
        self._poll_timer.start(300)
        self._refresh()

    def _build_research_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        lbl_fee = QLabel("FEE:")
        lbl_fee.setFont(mono_font(8, bold=True))
        lbl_fee.setStyleSheet(f"color: {TEXT_MUTED};")
        ctrl.addWidget(lbl_fee)

        self.cmb_fee = QComboBox()
        for key, label, _, _ in FEE_PRESETS:
            self.cmb_fee.addItem(label, key)
        self.cmb_fee.setStyleSheet(_input_style())
        ctrl.addWidget(self.cmb_fee)

        lbl_tau = QLabel("TAU bps:")
        lbl_tau.setFont(mono_font(8, bold=True))
        lbl_tau.setStyleSheet(f"color: {TEXT_MUTED};")
        ctrl.addWidget(lbl_tau)

        self.spn_tau = QDoubleSpinBox()
        self.spn_tau.setRange(0.05, 5.00)
        self.spn_tau.setSingleStep(0.05)
        self.spn_tau.setDecimals(2)
        self.spn_tau.setValue(1.00)
        self.spn_tau.setToolTip("Label threshold (bps) for TRAIN BTC ONNX. ~1.0 bps balances DOWN/FLAT/UP around typical 2s BTC moves.")
        self.spn_tau.setStyleSheet(_input_style())
        ctrl.addWidget(self.spn_tau)

        lbl_res = QLabel("GRID:")
        lbl_res.setFont(mono_font(8, bold=True))
        lbl_res.setStyleSheet(f"color: {TEXT_MUTED};")
        ctrl.addWidget(lbl_res)

        self.cmb_resample = QComboBox()
        for r_lbl, r_ms in (("1000ms (1s)", 1000), ("500ms", 500), ("250ms", 250), ("RAW", 0)):
            self.cmb_resample.addItem(r_lbl, r_ms)
        self.cmb_resample.setToolTip("Time-grid downsampling before labeling to cut overlapping burst noise.")
        self.cmb_resample.setStyleSheet(_input_style())
        ctrl.addWidget(self.cmb_resample)

        self.btn_rec = QPushButton("START RECORDING")
        self.btn_rec.setStyleSheet(_lab_btn_style("#070A0F", EMERALD, EMERALD, "#34D399"))
        ctrl.addWidget(self.btn_rec)

        self.btn_train = QPushButton("TRAIN BTC ONNX")
        self.btn_train.setStyleSheet(_lab_btn_style("#070A0F", CYAN, CYAN, "#38BDF8"))
        ctrl.addWidget(self.btn_train)
        ctrl.addStretch(1)

        self.lbl_model_src = QLabel("MODEL: SYNTHETIC OOD")
        self.lbl_model_src.setFont(mono_font(8, bold=True))
        self.lbl_model_src.setStyleSheet(f"color: {AMBER};")
        ctrl.addWidget(self.lbl_model_src)
        lay.addLayout(ctrl)

        self.lbl_rec_info = QLabel("Recorder: idle · CSV output -> data/live_recordings/")
        self.lbl_rec_info.setFont(mono_font(8))
        self.lbl_rec_info.setStyleSheet(f"color: {TEXT_MUTED};")
        lay.addWidget(self.lbl_rec_info)

        self.tbl_score = QTableWidget(3, 6)
        self.tbl_score.setHorizontalHeaderLabels(
            ["HORIZON", "EVALUATED", "PENDING", "HIT RATE %", "MARKOUT (bps)", "NET AFTER RT FEE (bps)"]
        )
        self.tbl_score.verticalHeader().setVisible(False)
        self.tbl_score.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_score.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_score.setStyleSheet(_table_style())
        lay.addWidget(self.tbl_score, stretch=1)

        self.lbl_train_status = QLabel(
            "Tip: Switch to LIVE: BTCUSDT, record ~4+ mins for 1000ms (1s) grid (or switch GRID to 500ms/250ms for shorter tests), then click TRAIN BTC ONNX."
        )
        self.lbl_train_status.setFont(mono_font(8))
        self.lbl_train_status.setStyleSheet(f"color: {TEXT_MUTED};")
        self.lbl_train_status.setWordWrap(True)
        lay.addWidget(self.lbl_train_status)

        self.cmb_fee.currentIndexChanged.connect(self._on_fee_changed)
        self.btn_rec.clicked.connect(self._on_toggle_rec)
        self.btn_train.clicked.connect(self._on_train_clicked)
        return w

    def _build_demo_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        form = QFormLayout()
        form.setSpacing(6)

        def _flbl(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setFont(mono_font(8, bold=True))
            lbl.setStyleSheet(f"color: {TEXT_PRIMARY};")
            return lbl

        self.cmb_venue = QComboBox()
        for key, label in DEMO_VENUES:
            self.cmb_venue.addItem(label, key)
        self.cmb_venue.setStyleSheet(_input_style())
        form.addRow(_flbl("Demo Venue:"), self.cmb_venue)

        self.txt_key = QLineEdit()
        self.txt_key.setPlaceholderText("Demo API Key (memory only — never saved to disk)")
        self.txt_key.setStyleSheet(_input_style())
        form.addRow(_flbl("API Key:"), self.txt_key)

        self.txt_secret = QLineEdit()
        self.txt_secret.setEchoMode(QLineEdit.EchoMode.Password)
        self.txt_secret.setPlaceholderText("Demo API Secret (memory only — never saved to disk)")
        self.txt_secret.setStyleSheet(_input_style())
        form.addRow(_flbl("API Secret:"), self.txt_secret)

        lim_row = QHBoxLayout()
        self.spn_qty = QDoubleSpinBox()
        self.spn_qty.setRange(0.0001, 0.05)
        self.spn_qty.setSingleStep(0.0005)
        self.spn_qty.setDecimals(4)
        self.spn_qty.setValue(0.001)
        self.spn_qty.setStyleSheet(_input_style())
        lim_row.addWidget(_flbl("Order Qty (BTC):"))
        lim_row.addWidget(self.spn_qty)
        self.spn_notional = QDoubleSpinBox()
        self.spn_notional.setRange(10.0, 5000.0)
        self.spn_notional.setValue(250.0)
        self.spn_notional.setStyleSheet(_input_style())
        lim_row.addWidget(_flbl("Max Notional ($):"))
        lim_row.addWidget(self.spn_notional)
        lim_row.addStretch(1)
        form.addRow(_flbl("Safety Caps:"), lim_row)
        lay.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_demo_conn = QPushButton("TEST CONNECTION")
        self.btn_demo_conn.setStyleSheet(_lab_btn_style(CYAN, "#0F2233", CYAN, "#16354F"))
        self.btn_demo_exec = QPushButton("ENABLE DEMO EXEC")
        self.btn_demo_exec.setEnabled(False)
        self.btn_demo_exec.setStyleSheet(_lab_btn_style(EMERALD, "#0D241C", EMERALD, "#133B2C"))
        self.btn_demo_cxl = QPushButton("CANCEL ALL ORDERS")
        self.btn_demo_cxl.setEnabled(False)
        self.btn_demo_cxl.setStyleSheet(_lab_btn_style("#FFFFFF", "#B91C1C", CRIMSON, "#DC2626"))
        for b in (self.btn_demo_conn, self.btn_demo_exec, self.btn_demo_cxl):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.lbl_demo_status = QLabel("Demo Status: Disconnected (strictly locked to demo-api.binance.com / api-demo.bybit.com)")
        self.lbl_demo_status.setFont(mono_font(8, bold=True))
        self.lbl_demo_status.setStyleSheet(f"color: {TEXT_MUTED};")
        self.lbl_demo_status.setWordWrap(True)
        lay.addWidget(self.lbl_demo_status)

        tables_row = QHBoxLayout()
        self.tbl_bal = QTableWidget(0, 3)
        self.tbl_bal.setHorizontalHeaderLabels(["ASSET", "FREE", "LOCKED"])
        self.tbl_bal.verticalHeader().setVisible(False)
        self.tbl_bal.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_bal.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_bal.setStyleSheet(_table_style())

        self.tbl_orders = QTableWidget(0, 4)
        self.tbl_orders.setHorizontalHeaderLabels(["SIDE", "PRICE", "QTY", "STATUS"])
        self.tbl_orders.verticalHeader().setVisible(False)
        self.tbl_orders.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_orders.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_orders.setStyleSheet(_table_style())

        self.tbl_fills = QTableWidget(0, 4)
        self.tbl_fills.setHorizontalHeaderLabels(["SIDE", "PRICE", "QTY", "FEE"])
        self.tbl_fills.verticalHeader().setVisible(False)
        self.tbl_fills.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_fills.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_fills.setStyleSheet(_table_style())

        tables_row.addWidget(self.tbl_bal, stretch=30)
        tables_row.addWidget(self.tbl_orders, stretch=35)
        tables_row.addWidget(self.tbl_fills, stretch=35)
        lay.addLayout(tables_row, stretch=1)

        self.cmb_venue.currentIndexChanged.connect(self._prefill_env_keys)
        self.btn_demo_conn.clicked.connect(self._on_demo_connect)
        self.btn_demo_exec.clicked.connect(self._on_toggle_demo_exec)
        self.btn_demo_cxl.clicked.connect(self._on_demo_cancel_all)
        self._prefill_env_keys()
        return w

    def _fill_scorecard_placeholders(self) -> None:
        for row, h_ms in enumerate((500, 2000, 5000)):
            vals = (f"{h_ms} ms", "0", "0", "—", "—", "—")
            for col, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it.setForeground(qcolor(TEXT_MUTED if col > 0 else TEXT_PRIMARY))
                self.tbl_score.setItem(row, col, it)

    def _has_recorded_csvs(self) -> bool:
        return RECORDINGS_DIR.exists() and any(RECORDINGS_DIR.glob("btcusdt_*.csv"))

    def _handle_switch_live(self) -> None:
        if self._on_switch_live is not None:
            self._on_switch_live()
            self._refresh()

    def _prefill_env_keys(self) -> None:
        venue = str(self.cmb_venue.currentData() or "binance_demo")
        k, s = load_env_demo_keys(venue)
        if k and not self.txt_key.text():
            self.txt_key.setText(k)
        if s and not self.txt_secret.text():
            self.txt_secret.setText(s)

    def _on_fee_changed(self, idx: int) -> None:
        lw = self._get_live_worker()
        if lw is None:
            return
        key = str(self.cmb_fee.itemData(idx) or "spot_10")
        lw.send_command("set_fee_preset", key)

    def _on_toggle_rec(self) -> None:
        lw = self._get_live_worker()
        if lw is None:
            self.lbl_rec_info.setText("Switch to LIVE: BTCUSDT first to start recording.")
            return
        is_rec = bool(lw.is_recording()) if hasattr(lw, "is_recording") else bool(
            ((lw.latest_snapshot() or {}).get("research") or {}).get("recording")
        )
        if is_rec:
            lw.send_command("stop_recording")
            self.lbl_rec_info.setText("Recorder: stopping and flushing CSV...")
        else:
            lw.send_command("start_recording")
            self.lbl_rec_info.setText("Recorder: starting CSV stream...")

    def _on_train_clicked(self) -> None:
        if self._train_worker is not None and self._train_worker.isRunning():
            return
        if not self._has_recorded_csvs():
            self.lbl_train_status.setText("No recorded CSVs yet — switch to LIVE: BTCUSDT and record >= 200 rows first.")
            self.lbl_train_status.setStyleSheet(f"color: {AMBER};")
            return
        self.btn_train.setEnabled(False)
        tau = float(self.spn_tau.value())
        raw_res = self.cmb_resample.currentData()
        res_ms = 1000 if raw_res is None else int(raw_res)
        self.lbl_train_status.setText(
            f"Training BTCUSDT ONNX (grid={res_ms}ms, tau={tau:.2f} bps, purged split)..."
        )
        self.lbl_train_status.setStyleSheet(f"color: {AMBER};")
        self._train_worker = LiveTrainWorker(tau_bps=tau, resample_ms=res_ms)
        self._train_worker.done.connect(self._on_train_done)
        self._train_worker.failed.connect(self._on_train_fail)
        self._train_worker.start()

    def _on_train_done(self, meta: dict) -> None:
        self.btn_train.setEnabled(True)
        tm = meta.get("test_metrics") or {}
        mb = meta.get("majority_baseline") or {}
        edge = float(tm.get("edge_vs_maj", 0.0))
        self.lbl_train_status.setText(
            f"SAVED ({meta.get('selected_model')}) | {meta.get('resample_ms', 0)}ms n={meta.get('sampled_rows', 0)} | "
            f"TEST acc={tm.get('acc', 0):.3f} (maj={mb.get('test_maj_share', 0):.3f}, edge={edge:+.3f}) "
            f"f1={tm.get('macro_f1', 0):.3f} | parity={meta.get('onnx_parity_max_abs_diff', 0):.2e}"
        )
        self.lbl_train_status.setStyleSheet(f"color: {EMERALD if edge > 0.02 else AMBER};")
        lw = self._get_live_worker()
        if lw is not None:
            lw.send_command("reload_model")

    def _on_train_fail(self, err: str) -> None:
        self.btn_train.setEnabled(True)
        self.lbl_train_status.setText(f"Train error: {err}")
        self.lbl_train_status.setStyleSheet(f"color: {CRIMSON};")

    def _on_demo_connect(self) -> None:
        lw = self._get_live_worker()
        if lw is None:
            self.lbl_demo_status.setText("Switch HUD FEED to LIVE: BTCUSDT first.")
            self.lbl_demo_status.setStyleSheet(f"color: {AMBER};")
            return
        venue = str(self.cmb_venue.currentData() or "binance_demo")
        key = self.txt_key.text().strip()
        sec = self.txt_secret.text().strip()
        if not key or not sec:
            self.lbl_demo_status.setText("Enter Demo API Key & Secret (from Binance Demo Trading / Bybit Demo).")
            self.lbl_demo_status.setStyleSheet(f"color: {GOLD_WARN};")
            return
        if self._broker is not None:
            self._broker.stop()
        client = create_demo_client(venue, key, sec)
        self._broker = DemoBrokerAdapter(
            client,
            order_qty_btc=float(self.spn_qty.value()),
            max_notional_usd=float(self.spn_notional.value()),
        )
        self._broker.request_connect()
        lw.send_command("attach_demo_broker", self._broker)
        self.lbl_demo_status.setText(f"Connecting to {client.base_url} ...")
        self.lbl_demo_status.setStyleSheet(f"color: {AMBER};")

    def _on_toggle_demo_exec(self) -> None:
        if self._broker is None:
            return
        self._broker.set_enabled(not self._broker.enabled)

    def _on_demo_cancel_all(self) -> None:
        if self._broker is not None:
            self._broker.cancel_all_async("LIVE_LAB_BTN")

    def _refresh(self) -> None:
        lw = self._get_live_worker()
        training_busy = self._train_worker is not None and self._train_worker.isRunning()
        has_csv = self._has_recorded_csvs()

        if lw is None:
            self.lbl_banner.setText("SIM mode active — switch FEED to LIVE: BTCUSDT to use Recorder, Scorecard & Demo API.")
            self.lbl_banner.setStyleSheet(
                f"color: {AMBER}; background: #2A1F0C; border: 1px solid {AMBER}; border-radius: 4px; padding: 6px 10px;"
            )
            self.btn_switch_live.setVisible(self._on_switch_live is not None)
            self.btn_rec.setEnabled(False)
            self.btn_rec.setToolTip("Switch to LIVE: BTCUSDT first")
            self.cmb_fee.setEnabled(False)
            self.cmb_fee.setToolTip("Switch to LIVE: BTCUSDT first")
            self.btn_demo_conn.setEnabled(False)
            self.btn_demo_conn.setToolTip("Switch to LIVE: BTCUSDT first")
            self.btn_demo_exec.setEnabled(False)
            self.btn_demo_cxl.setEnabled(False)
            self.btn_train.setEnabled(has_csv and not training_busy)
            self.btn_train.setToolTip(
                "" if has_csv else "No recorded CSVs yet — switch to LIVE: BTCUSDT and record first"
            )
            return

        self.btn_switch_live.setVisible(False)
        self.btn_rec.setEnabled(True)
        self.btn_rec.setToolTip("")
        self.cmb_fee.setEnabled(True)
        self.cmb_fee.setToolTip("")
        self.btn_demo_conn.setEnabled(True)
        self.btn_demo_conn.setToolTip("")
        self.btn_train.setEnabled(has_csv and not training_busy)
        self.btn_train.setToolTip(
            "" if has_csv else "Start recording and collect >= 200 rows first"
        )

        snap = lw.latest_snapshot() or {}
        src = str(snap.get("feed_source") or "LIVE")
        feed_running = bool(snap.get("sim_running", True))
        res = snap.get("research") or {}
        rec = bool(res.get("recording"))
        msrc = str(res.get("model_source") or "synthetic_ood")
        self.lbl_banner.setText(
            f"LIVE STREAM: {src} · BTCUSDT · Fee={res.get('maker_fee_bps', 10)} bps · Model={msrc.upper()}"
        )
        self.lbl_banner.setStyleSheet(
            f"color: {EMERALD}; background: #0D241C; border: 1px solid {EMERALD}; border-radius: 4px; padding: 6px 10px;"
        )

        if self._rec_btn_state is not rec:
            self._rec_btn_state = rec
            self.btn_rec.setText("STOP RECORDING" if rec else "START RECORDING")
            self.btn_rec.setStyleSheet(
                _lab_btn_style("#FFFFFF", "#B91C1C", CRIMSON, "#DC2626")
                if rec
                else _lab_btn_style("#070A0F", EMERALD, EMERALD, "#34D399")
            )

        rows_n = int(res.get("rec_rows", 0))
        extra = ""
        if rec and not feed_running:
            extra = " (feed PAUSED — press PLAY/Space to capture rows)"
        elif rec and rows_n == 0:
            extra = " (waiting for live ticks...)"
        self.lbl_rec_info.setText(
            f"Recorder: {'ACTIVE' if rec else 'idle'} · rows={rows_n:,} · "
            f"elapsed={res.get('rec_elapsed_s', 0.0):.0f}s · file={res.get('rec_path') or '—'}{extra}"
        )
        self.lbl_model_src.setText("MODEL: BTC-LIVE ONNX" if msrc == "btc_live" else "MODEL: SYNTHETIC OOD")
        self.lbl_model_src.setStyleSheet(f"color: {EMERALD if msrc == 'btc_live' else AMBER};")

        sc = res.get("scorecard") or {}
        horizons = sc.get("horizons") or []
        if horizons:
            for row, h in enumerate(horizons[:3]):
                ev_n = int(h.get("evaluated", 0))
                net_bps = float(h.get("net_after_fee_bps", 0.0))
                if ev_n == 0:
                    vals = [
                        (f"{h['horizon_ms']} ms", TEXT_PRIMARY),
                        ("0", TEXT_MUTED),
                        (str(h["pending"]), TEXT_MUTED),
                        ("—", TEXT_MUTED),
                        ("—", TEXT_MUTED),
                        ("—", TEXT_MUTED),
                    ]
                else:
                    vals = [
                        (f"{h['horizon_ms']} ms", TEXT_PRIMARY),
                        (str(ev_n), TEXT_PRIMARY),
                        (str(h["pending"]), TEXT_MUTED),
                        (f"{h['hit_rate_pct']:.1f}%", EMERALD if h["hit_rate_pct"] >= 52.0 else AMBER),
                        (f"{h['mean_markout_bps']:+.3f}", EMERALD if h["mean_markout_bps"] > 0 else CRIMSON),
                        (f"{net_bps:+.3f}", EMERALD if net_bps > 0 else CRIMSON),
                    ]
                for col, (txt, c_hex) in enumerate(vals):
                    it = QTableWidgetItem(txt)
                    it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    it.setForeground(qcolor(c_hex))
                    self.tbl_score.setItem(row, col, it)

        # Part B Demo Exec snapshot
        ds = snap.get("demo_exec") or (self._broker.snapshot() if self._broker is not None else None)
        if not ds:
            return
        conn = bool(ds.get("connected"))
        enab = bool(ds.get("enabled"))
        self.btn_demo_exec.setEnabled(conn)
        self.btn_demo_cxl.setEnabled(conn)
        if self._demo_btn_state is not enab:
            self._demo_btn_state = enab
            self.btn_demo_exec.setText("STOP DEMO EXEC" if enab else "ENABLE DEMO EXEC")
            self.btn_demo_exec.setStyleSheet(
                _lab_btn_style("#070A0F", AMBER, AMBER, "#FBBF24")
                if enab
                else _lab_btn_style(EMERALD, "#0D241C", EMERALD, "#133B2C")
            )
        err = str(ds.get("last_error") or "")
        st_txt = f"{ds.get('status_msg')} · {ds.get('base_url')} · RTT {ds.get('rtt_ms', 0):.0f} ms"
        if err:
            st_txt += f" · ERR: {err[:80]}"
        self.lbl_demo_status.setText(st_txt)
        self.lbl_demo_status.setStyleSheet(f"color: {CRIMSON if err else (EMERALD if enab else CYAN)};")

        bals = ds.get("balances") or []
        self.tbl_bal.setRowCount(len(bals))
        for r, b in enumerate(bals):
            for c, k in enumerate(("asset", "free", "locked")):
                self.tbl_bal.setItem(r, c, QTableWidgetItem(str(b.get(k, ""))))

        ords = ds.get("open_orders") or []
        self.tbl_orders.setRowCount(len(ords))
        for r, o in enumerate(ords):
            for c, val in enumerate((o.get("side", "").upper(), o.get("price_str", ""), o.get("qty_str", ""), o.get("status", ""))):
                self.tbl_orders.setItem(r, c, QTableWidgetItem(str(val)))

        fills = ds.get("recent_trades") or []
        self.tbl_fills.setRowCount(len(fills))
        for r, f in enumerate(fills):
            for c, k in enumerate(("side", "price", "qty", "fee")):
                self.tbl_fills.setItem(r, c, QTableWidgetItem(str(f.get(k, ""))))

    def closeEvent(self, event) -> None:  # noqa: N802
        self._poll_timer.stop()
        if self._train_worker is not None and self._train_worker.isRunning():
            self._train_worker.wait(2000)
        super().closeEvent(event)