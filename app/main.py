from __future__ import annotations

import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from app.ui.main_window import QuantExchangeWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Quant Exchange AI")
    win = QuantExchangeWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())