from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES: Tuple[str, ...] = (
    "obi_l1",
    "obi_l3",
    "obi_l6",
    "obi_weighted",
    "micro_div_ticks",
    "spread_ticks",
    "slope_diff",
    "tfi_500ms",
    "tfi_2000ms",
    "mid_ret_250ms",
    "mid_ret_1000ms",
    "realized_vol_ticks",
)

N_FEATURES = len(FEATURE_NAMES)
NS_PER_MS = 1_000_000


def _imbalance(bids: Sequence[Tuple[int, int, int]], asks: Sequence[Tuple[int, int, int]], k: int) -> float:
    bq = sum(float(q) for _, q, _ in bids[:k])
    aq = sum(float(q) for _, q, _ in asks[:k])
    denom = bq + aq
    return (bq - aq) / denom if denom > 0.0 else 0.0


def _weighted_imbalance(bids: Sequence[Tuple[int, int, int]], asks: Sequence[Tuple[int, int, int]], k: int = 8) -> float:
    bw = 0.0
    aw = 0.0
    for i, (_, q, _) in enumerate(bids[:k]):
        bw += float(q) * math.exp(-0.45 * i)
    for i, (_, q, _) in enumerate(asks[:k]):
        aw += float(q) * math.exp(-0.45 * i)
    denom = bw + aw
    return (bw - aw) / denom if denom > 0.0 else 0.0


class FeatureExtractor:
    """Zero-leakage microstructure feature extractor.

    Only consumes the bot's delayed market view and trade prints whose
    timestamp_ns <= view["timestamp_ns"]. Never reads live book or fair value.
    """

    def __init__(self, max_history_ms: int = 4_000) -> None:
        self._max_history_ns = max_history_ms * NS_PER_MS
        self._mid_hist: Deque[Tuple[int, float]] = deque()
        self._trades: Deque[Tuple[int, int, float, int]] = deque()  # (ts_ns, seq_id, signed_qty, abs_qty)
        self._last_seen_seq: int = -1
        self._last_mid_ts: int = -1

    def reset(self) -> None:
        self._mid_hist.clear()
        self._trades.clear()
        self._last_seen_seq = -1
        self._last_mid_ts = -1

    def ingest_tape(self, tape: Sequence[dict], max_ts_ns: int) -> None:
        """Ingests strictly non-future trades (ts <= max_ts_ns) in chronological order."""
        new_items: List[Tuple[int, int, float, int]] = []
        for t in tape:
            ts = int(t["timestamp_ns"])
            if ts > max_ts_ns:
                continue
            seq_id = int(t.get("seq_id", 0))
            if seq_id <= self._last_seen_seq:
                continue
            qty = int(t["qty"])
            signed = float(qty) if str(t["taker_side"]) == "bid" else -float(qty)
            new_items.append((ts, seq_id, signed, qty))

        if not new_items:
            return
        new_items.sort(key=lambda x: (x[0], x[1]))
        for item in new_items:
            self._trades.append(item)
            if item[1] > self._last_seen_seq:
                self._last_seen_seq = item[1]

        cutoff = max_ts_ns - self._max_history_ns
        while self._trades and self._trades[0][0] < cutoff:
            self._trades.popleft()

    def _record_mid(self, ts_ns: int, mid: float) -> None:
        if ts_ns > self._last_mid_ts:
            self._mid_hist.append((ts_ns, mid))
            self._last_mid_ts = ts_ns
        elif self._mid_hist and ts_ns == self._last_mid_ts:
            self._mid_hist[-1] = (ts_ns, mid)

        cutoff = ts_ns - self._max_history_ns
        while self._mid_hist and self._mid_hist[0][0] < cutoff:
            self._mid_hist.popleft()

    def _mid_at_or_before(self, target_ts: int, fallback: float) -> float:
        for ts, mid in reversed(self._mid_hist):
            if ts <= target_ts:
                return mid
        return self._mid_hist[0][1] if self._mid_hist else fallback

    def _tfi(self, now_ns: int, window_ms: int) -> float:
        cutoff = now_ns - window_ms * NS_PER_MS
        signed_sum = 0.0
        vol_sum = 0.0
        for ts, _, s_qty, qty in reversed(self._trades):
            if ts < cutoff:
                break
            signed_sum += s_qty
            vol_sum += float(qty)
        return signed_sum / vol_sum if vol_sum > 0.0 else 0.0

    def realized_vol(self, now_ns: int, window_ms: int = 2_000, default: float = 1.8) -> float:
        """Std dev of successive delayed mid price changes (in ticks) inside window."""
        cutoff = now_ns - window_ms * NS_PER_MS
        mids = [m for ts, m in self._mid_hist if ts >= cutoff]
        if len(mids) < 5:
            return default
        diffs = [mids[i] - mids[i - 1] for i in range(1, len(mids))]
        mean_d = sum(diffs) / float(len(diffs))
        var = sum((d - mean_d) ** 2 for d in diffs) / float(len(diffs))
        # Scale step-volatility roughly to a ~100ms decision horizon
        return max(0.5, min(15.0, math.sqrt(var) * 1.4))

    def extract(self, view: dict, tape: Optional[Sequence[dict]] = None) -> Optional[np.ndarray]:
        """Returns shape (12,) float32 feature array, or None if book is one-sided."""
        bids = view.get("bids") or []
        asks = view.get("asks") or []
        if not bids or not asks:
            return None

        view_ts = int(view["timestamp_ns"])
        if tape:
            self.ingest_tape(tape, max_ts_ns=view_ts)

        bb_px, bb_qty, _ = bids[0]
        ba_px, ba_qty, _ = asks[0]
        bb_px_f = float(bb_px)
        ba_px_f = float(ba_px)
        mid = 0.5 * (bb_px_f + ba_px_f)
        spread = max(0.0, ba_px_f - bb_px_f)
        self._record_mid(view_ts, mid)

        top_sum = float(bb_qty) + float(ba_qty)
        if top_sum > 0.0:
            micro = (bb_px_f * float(ba_qty) + ba_px_f * float(bb_qty)) / top_sum
        else:
            micro = mid
        micro_div = max(-5.0, min(5.0, micro - mid))

        # Slope diff: relative concentration at touch vs deeper levels (negative => thin bids)
        b_near = float(sum(q for _, q, _ in bids[:2]))
        b_deep = float(sum(q for _, q, _ in bids[2:8])) + 1.0
        a_near = float(sum(q for _, q, _ in asks[:2]))
        a_deep = float(sum(q for _, q, _ in asks[2:8])) + 1.0
        slope_diff = max(-3.0, min(3.0, (b_near / b_deep) - (a_near / a_deep)))

        obi_l1 = _imbalance(bids, asks, 1)
        obi_l3 = _imbalance(bids, asks, 3)
        obi_l6 = _imbalance(bids, asks, 6)
        obi_w = _weighted_imbalance(bids, asks, 8)

        tfi_500 = self._tfi(view_ts, 500)
        tfi_2000 = self._tfi(view_ts, 2_000)

        m_250 = self._mid_at_or_before(view_ts - 250 * NS_PER_MS, mid)
        m_1000 = self._mid_at_or_before(view_ts - 1_000 * NS_PER_MS, mid)
        ret_250 = max(-20.0, min(20.0, mid - m_250))
        ret_1000 = max(-40.0, min(40.0, mid - m_1000))
        vol = self.realized_vol(view_ts, window_ms=2_000)

        return np.array(
            [
                obi_l1,
                obi_l3,
                obi_l6,
                obi_w,
                micro_div,
                min(40.0, spread),
                slope_diff,
                tfi_500,
                tfi_2000,
                ret_250,
                ret_1000,
                vol,
            ],
            dtype=np.float32,
        )