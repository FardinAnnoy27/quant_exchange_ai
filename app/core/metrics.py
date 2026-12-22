from __future__ import annotations

from typing import Optional, Sequence, Tuple

Level = Tuple[int, int, int]  # (price_tick, qty, order_count)


def format_price(ticks: Optional[int]) -> str:
    if ticks is None:
        return "---.--"
    sign = "-" if ticks < 0 else ""
    t = abs(int(ticks))
    return f"{sign}{t // 100}.{t % 100:02d}"


def format_dollars(val: float, signed: bool = False) -> str:
    if signed:
        sign = "+" if val >= 0 else "-"
        return f"{sign}${abs(val):,.2f}"
    return f"${val:,.2f}"


def format_sim_time(ns: int) -> str:
    sec = max(0.0, ns / 1e9)
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def compute_micro_price_and_obi(
    bids: Sequence[Level], asks: Sequence[Level], levels: int = 3
) -> Tuple[Optional[float], float]:
    """Returns (micro_price_ticks, top_k_order_book_imbalance in [-1, 1])."""
    if not bids or not asks:
        return None, 0.0
    bb_px, bb_qty, _ = bids[0]
    ba_px, ba_qty, _ = asks[0]
    top_sum = bb_qty + ba_qty
    if top_sum > 0:
        micro = (bb_px * ba_qty + ba_px * bb_qty) / float(top_sum)
    else:
        micro = (bb_px + ba_px) / 2.0

    bid_depth = sum(q for _, q, _ in bids[:levels])
    ask_depth = sum(q for _, q, _ in asks[:levels])
    total = bid_depth + ask_depth
    obi = (bid_depth - ask_depth) / float(total) if total > 0 else 0.0
    return micro, obi

# --- phase6 unix-epoch guard ---
_orig_format_sim_time = format_sim_time


def format_sim_time(ts_ns: int) -> str:
    val = int(ts_ns)
    if val >= 1_000_000_000_000_000:
        from datetime import datetime
        return datetime.fromtimestamp(val / 1_000_000_000.0).strftime("%H:%M:%S")
    return _orig_format_sim_time(val)
