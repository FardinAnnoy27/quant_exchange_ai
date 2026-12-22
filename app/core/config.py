from PyQt6.QtGui import QColor, QFont

# Color palette — Obsidian dark institutional HUD
BG_ROOT = "#070A0F"
BG_BAR = "#0A0E14"
BG_PANEL = "#0D1219"
BG_PANEL_ALT = "#101722"
BG_ROW_HOVER = "#152030"
BORDER_SUBTLE = "#1C2635"
BORDER_STRONG = "#29384D"

TEXT_PRIMARY = "#E2E8F0"
TEXT_MUTED = "#64748B"
TEXT_DIM = "#475569"

EMERALD = "#00E396"
EMERALD_SOFT = "#0D2F24"
CRIMSON = "#FF4560"
CRIMSON_SOFT = "#35121B"
BLUE_DEPTH = "#388BFF"
BLUE_FILL = "#163158"
AMBER = "#F59E0B"
AMBER_SOFT = "#34240B"
CYAN = "#38BDF8"
CYAN_SOFT = "#0E2A3D"
VIOLET = "#A78BFA"
GOLD_WARN = "#FFB020"

# Simulator defaults
SIM_SEED = 2026
BOT_ACCOUNT_ID = 100
MAKER_FEE_BPS = -1
TAKER_FEE_BPS = 3
INITIAL_MID_TICKS = 10_000  # $100.00
BOT_INITIAL_CASH = 100_000.0
BOT_INITIAL_SHARES = 500
BOT_MAX_POSITION = 150
BOT_MAX_ORDER_QTY = 50
BOT_MAX_DRAWDOWN = 2_500.0

CANDLE_BUCKET_NS = 1_000_000_000  # 1s simulated candles

MONO_FAMILIES = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New"]


def qcolor(hex_str: str, alpha: int = 255) -> QColor:
    c = QColor(hex_str)
    c.setAlpha(alpha)
    return c


def mono_font(size: int = 9, bold: bool = False, demi: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setPointSize(size)
    if bold:
        f.setWeight(QFont.Weight.Bold)
    elif demi:
        f.setWeight(QFont.Weight.DemiBold)
    else:
        f.setWeight(QFont.Weight.Normal)
    f.setStyleHint(QFont.StyleHint.Monospace)
    return f