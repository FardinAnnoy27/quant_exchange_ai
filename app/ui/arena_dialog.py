from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.bots.registry import BOT_TIERS
from app.core.arena import run_arena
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
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    mono_font,
    qcolor,
)

TIER_COLORS = {
    "onnx_ai": CYAN,
    "avellaneda_stoikov": AMBER,
    "naive": CRIMSON,
}


class ArenaWorker(QThread):
    finished_report = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, scenario: str, duration_ms: int) -> None:
        super().__init__()
        self._scenario = scenario
        self._duration_ms = duration_ms

    def run(self) -> None:
        try:
            rep = run_arena(
                scenario=self._scenario,
                duration_ms=self._duration_ms,
                model_path=Path("models") / "obi_alpha.onnx",
            )
            self.finished_report.emit(rep)
        except Exception as exc:
            self.failed.emit(str(exc))


class ArenaChartWidget(QWidget):
    """Overlaid average Net PnL curves for all 3 bot tiers."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._report: Optional[dict] = None
        self.setMinimumHeight(250)

    def set_report(self, report: dict) -> None:
        self._report = report
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), qcolor(BG_PANEL))
        p.setPen(QPen(qcolor(BORDER_SUBTLE), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 6.0, 6.0)

        if not self._report:
            p.setFont(mono_font(9))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Click RUN ARENA to compare Naive vs A-S vs ONNX AI")
            return

        results = self._report["results"]
        all_vals: List[float] = [0.0]
        for tier, _ in BOT_TIERS:
            all_vals.extend(float(x) for x in results[tier]["avg_pnl_curve"])
        v_min = min(all_vals)
        v_max = max(all_vals)
        span = max(20.0, v_max - v_min)
        v_min -= span * 0.12
        v_max += span * 0.12
        span = v_max - v_min

        plot = QRectF(56.0, 32.0, max(40.0, self.width() - 74.0), max(40.0, self.height() - 56.0))

        def y_of(v: float) -> float:
            return plot.bottom() - ((v - v_min) / span) * plot.height()

        p.setFont(mono_font(7))
        for i in range(5):
            frac = i / 4.0
            y = plot.top() + frac * plot.height()
            val = v_max - frac * span
            p.setPen(QPen(qcolor(BORDER_SUBTLE, 170), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(qcolor(TEXT_MUTED))
            p.drawText(QRectF(6.0, y - 7.0, 44.0, 14.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"${val:+.0f}")

        y0 = y_of(0.0)
        p.setPen(QPen(qcolor(TEXT_DIM, 200), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(plot.left(), y0), QPointF(plot.right(), y0))

        # Legend
        lx = plot.left()
        p.setFont(mono_font(8, bold=True))
        for tier, label in BOT_TIERS:
            col = qcolor(TIER_COLORS[tier])
            p.fillRect(QRectF(lx, 12.0, 12.0, 4.0), col)
            p.setPen(col)
            p.drawText(QRectF(lx + 16.0, 5.0, 120.0, 18.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
            lx += 126.0

        for tier, _ in reversed(BOT_TIERS):
            curve = results[tier]["avg_pnl_curve"]
            if len(curve) < 2:
                continue
            path = QPainterPath()
            for i, v in enumerate(curve):
                x = plot.left() + (i / float(len(curve) - 1)) * plot.width()
                y = y_of(float(v))
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(qcolor(TIER_COLORS[tier]), 2.2))
            p.drawPath(path)


class ArenaDialog(QDialog):
    """Side-by-side deterministic A/B Bot Arena modal inside the dark HUD."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("A/B Bot Arena  ·  Identical-Seed Comparison")
        self.resize(980, 560)
        self.setStyleSheet(f"QDialog {{ background-color: {BG_ROOT}; color: {TEXT_PRIMARY}; }}")
        self._worker: Optional[ArenaWorker] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        bar = QWidget()
        bar.setStyleSheet(f"background-color: {BG_BAR}; border: 1px solid {BORDER_SUBTLE}; border-radius: 6px;")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(10, 6, 10, 6)

        title = QLabel("A/B BOT ARENA  ·  SAME SEED · ZERO LEAKAGE")
        title.setFont(mono_font(9, bold=True))
        title.setStyleSheet(f"color: {CYAN}; border: none;")
        bl.addWidget(title)
        bl.addStretch(1)

        self.cmb_scenario = QComboBox()
        self.cmb_scenario.addItems(["all", "normal", "toxic", "flash_crash", "high_latency"])
        self.cmb_scenario.setStyleSheet(
            f"QComboBox {{ color: {TEXT_PRIMARY}; background: #131C2B; border: 1px solid {BORDER_STRONG}; border-radius: 4px; padding: 3px 8px; font-family: Consolas; }}"
        )
        bl.addWidget(self.cmb_scenario)

        self.btn_run = QPushButton("RUN ARENA")
        self.btn_run.setStyleSheet(
            f"QPushButton {{ color: #070A0F; background: {CYAN}; border: none; border-radius: 4px; padding: 5px 14px; font-family: Consolas; font-weight: 700; }}"
        )
        bl.addWidget(self.btn_run)
        lay.addWidget(bar)

        self.chart = ArenaChartWidget()
        lay.addWidget(self.chart, stretch=58)

        self.table = QTableWidget(3, 9)
        self.table.setHorizontalHeaderLabels(
            ["BOT", "NET PnL", "EX-REBATE", "FEES", "MAX DD", "INV RMS", "FILLS (M%)", "MARKOUT 500ms", "SHARPE (1s)"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setStyleSheet(
            f"""
            QTableWidget {{
                background: {BG_PANEL}; color: {TEXT_PRIMARY}; gridline-color: {BORDER_SUBTLE};
                border: 1px solid {BORDER_SUBTLE}; font-family: "Cascadia Mono", Consolas; font-size: 11px;
            }}
            QHeaderView::section {{
                background: {BG_BAR}; color: {TEXT_MUTED}; border: 1px solid {BORDER_SUBTLE};
                padding: 5px; font-weight: 700;
            }}
            """
        )
        lay.addWidget(self.table, stretch=36)

        self.lbl_status = QLabel("Ready — select a regime and click RUN ARENA")
        self.lbl_status.setFont(mono_font(8))
        self.lbl_status.setStyleSheet(f"color: {TEXT_MUTED};")
        lay.addWidget(self.lbl_status)

        self.btn_run.clicked.connect(self.start_run)

    def start_run(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        scen = self.cmb_scenario.currentText()
        self.btn_run.setEnabled(False)
        self.lbl_status.setText(f"Running {scen.upper()} episodes across 3 identical-seed simulators...")
        self.lbl_status.setStyleSheet(f"color: {AMBER};")
        self._worker = ArenaWorker(scen, duration_ms=18_000)
        self._worker.finished_report.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._worker.start()

    def _on_done(self, report: dict) -> None:
        self.btn_run.setEnabled(True)
        self.chart.set_report(report)
        results: Dict[str, dict] = report["results"]

        for row, (tier, label) in enumerate(BOT_TIERS):
            r = results[tier]
            vals = [
                (label, TIER_COLORS[tier]),
                (f"${r['net_pnl']:+.2f}", EMERALD if r["net_pnl"] >= 0 else CRIMSON),
                (f"${r['ex_rebate_pnl']:+.2f}", EMERALD if r["ex_rebate_pnl"] >= 0 else CRIMSON),
                (f"${r['net_fees']:+.2f}", EMERALD if r["net_fees"] <= 0 else CRIMSON),
                (f"${r['max_dd']:.2f}", TEXT_PRIMARY),
                (f"{r['inv_rms']:.1f}", TEXT_PRIMARY),
                (f"{r['fills']} ({r['maker_pct']:.0f}%)", TEXT_PRIMARY),
                (f"{r['markout_500ms']:+.2f} t", EMERALD if r["markout_500ms"] >= 0 else CRIMSON),
                (f"{r['sharpe_1s']:+.3f}", EMERALD if r["sharpe_1s"] >= 0 else CRIMSON),
            ]
            for col, (text, color_hex) in enumerate(vals):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setForeground(qcolor(color_hex))
                self.table.setItem(row, col, item)

        self.lbl_status.setText(
            f"Completed {report['episode_count']} identical-seed episodes ({report['scenario'].upper()})"
        )
        self.lbl_status.setStyleSheet(f"color: {EMERALD};")

    def _on_fail(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.lbl_status.setText(f"Arena error: {err}")
        self.lbl_status.setStyleSheet(f"color: {CRIMSON};")

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
        super().closeEvent(event)