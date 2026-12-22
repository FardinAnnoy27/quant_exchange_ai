from __future__ import annotations

import csv
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.bots.features import FEATURE_NAMES

NS_PER_MS = 1_000_000

FEE_PRESETS: Tuple[Tuple[str, str, float, float], ...] = (
    ("spot_10", "SPOT 10bps", 10.0, 10.0),
    ("spot_bnb", "BNB 7.5bps", 7.5, 7.5),
    ("fut_2", "FUT 2bps", 2.0, 5.5),
    ("sim_reb", "SIM -1bps", -1.0, 3.0),
)


def get_fee_preset(key: str) -> Tuple[str, str, float, float]:
    k = str(key).lower().strip()
    for entry in FEE_PRESETS:
        if entry[0] == k:
            return entry
    return FEE_PRESETS[0]


class LiveDataRecorder:
    """Crash-safe buffered CSV recorder for zero-leakage live L2 features."""

    def __init__(self, out_dir: str | Path = Path("data") / "live_recordings", flush_every: int = 20) -> None:
        self.out_dir = Path(out_dir)
        self.flush_every = max(1, int(flush_every))
        self._lock = threading.Lock()
        self._fh = None
        self._writer = None
        self._pending_since_flush = 0
        self.active = False
        self.row_count = 0
        self.file_path: Optional[Path] = None
        self._started_mono: float = 0.0
        self._last_elapsed_s: float = 0.0

    def start(self, symbol: str = "btcusdt") -> Path:
        with self._lock:
            if self.active and self.file_path is not None:
                return self.file_path
            self.out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self.out_dir / f"{symbol.lower()}_{stamp}.csv"
            fh = path.open("w", newline="", encoding="utf-8")
            writer = csv.writer(fh)
            writer.writerow(["ts_ns", "best_bid", "best_ask", "mid_ticks", "spread_ticks", *FEATURE_NAMES])
            fh.flush()
            self._fh = fh
            self._writer = writer
            self._pending_since_flush = 0
            self.file_path = path
            self.row_count = 0
            self._started_mono = time.monotonic()
            self._last_elapsed_s = 0.0
            self.active = True
            return path

    def record_row(self, ts_ns: int, best_bid: int, best_ask: int, feats: Sequence[float]) -> bool:
        if len(feats) != len(FEATURE_NAMES):
            return False
        mid = 0.5 * (float(best_bid) + float(best_ask))
        spread = float(best_ask - best_bid)
        if not np.all(np.isfinite(np.asarray(feats, dtype=np.float64))):
            return False
        with self._lock:
            if not self.active or self._writer is None or self._fh is None:
                return False
            self._writer.writerow(
                [int(ts_ns), int(best_bid), int(best_ask), f"{mid:.2f}", f"{spread:.2f}", *(f"{float(v):.6f}" for v in feats)]
            )
            self.row_count += 1
            self._pending_since_flush += 1
            if self._pending_since_flush >= self.flush_every:
                self._fh.flush()
                self._pending_since_flush = 0
            return True

    def stop(self) -> Optional[Path]:
        with self._lock:
            path = self.file_path
            if self._fh is not None:
                try:
                    self._fh.flush()
                    self._fh.close()
                except Exception:
                    pass
            self._fh = None
            self._writer = None
            self._pending_since_flush = 0
            if self.active and self._started_mono > 0.0:
                self._last_elapsed_s = max(0.0, time.monotonic() - self._started_mono)
            self.active = False
            return path

    def status(self) -> Dict[str, object]:
        with self._lock:
            elapsed = (time.monotonic() - self._started_mono) if self.active else self._last_elapsed_s
            return {
                "recording": self.active,
                "rec_rows": self.row_count,
                "rec_path": str(self.file_path) if self.file_path else "",
                "rec_elapsed_s": elapsed,
            }


class ShadowPredictionTracker:
    """Evaluates live directional predictions at 500ms, 2s, and 5s forward horizons."""

    def __init__(
        self,
        horizons_ms: Sequence[int] = (500, 2000, 5000),
        dir_threshold: float = 0.04,
        max_eval_window: int = 400,
        min_record_gap_ms: int = 0,
    ) -> None:
        self.horizons_ms: Tuple[int, ...] = tuple(int(h) for h in horizons_ms)
        self.dir_threshold = float(dir_threshold)
        self.max_eval_window = int(max_eval_window)
        self.min_record_gap_ms = max(0, int(min_record_gap_ms))
        self._lock = threading.Lock()
        self._pending: Dict[int, Deque[Tuple[int, float, int]]] = {}
        self._evals: Dict[int, Deque[Tuple[int, float, float]]] = {}
        self._total_calls = 0
        self._dir_calls = 0
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._pending = {h: deque() for h in self.horizons_ms}
            self._evals = {h: deque(maxlen=self.max_eval_window) for h in self.horizons_ms}
            self._total_calls = 0
            self._dir_calls = 0
            self._last_record_ns = -1

    def record(self, ts_ns: int, mid_ticks: float, alpha: Optional[float]) -> None:
        if alpha is None or mid_ticks <= 0.0:
            return
        sign = 0
        if alpha >= self.dir_threshold:
            sign = 1
        elif alpha <= -self.dir_threshold:
            sign = -1
        with self._lock:
            self._total_calls += 1
            if sign == 0:
                return
            if self.min_record_gap_ms > 0 and self._last_record_ns >= 0:
                if (int(ts_ns) - self._last_record_ns) < self.min_record_gap_ms * NS_PER_MS:
                    return
            self._last_record_ns = int(ts_ns)
            self._dir_calls += 1
            for h in self.horizons_ms:
                self._pending[h].append((int(ts_ns), float(mid_ticks), sign))

    def update_mid(self, now_ns: int, mid_ticks: float) -> None:
        if mid_ticks <= 0.0:
            return
        now_i = int(now_ns)
        mid_f = float(mid_ticks)
        with self._lock:
            for h in self.horizons_ms:
                h_ns = h * NS_PER_MS
                dq = self._pending[h]
                while dq and (dq[0][0] + h_ns) <= now_i:
                    ts0, ref_mid, sign = dq.popleft()
                    delta_ticks = sign * (mid_f - ref_mid)
                    markout_bps = sign * ((mid_f - ref_mid) / ref_mid) * 10_000.0 if ref_mid > 0 else 0.0
                    hit = 1 if delta_ticks > 0.0 else 0
                    self._evals[h].append((hit, delta_ticks, markout_bps))

    def summary(self, fee_bps: float = 10.0) -> Dict[str, object]:
        rt_fee = 2.0 * float(fee_bps)
        rows: List[Dict[str, float | int]] = []
        with self._lock:
            for h in self.horizons_ms:
                ev = list(self._evals[h])
                n = len(ev)
                if n > 0:
                    hits = sum(x[0] for x in ev)
                    hit_rate = 100.0 * hits / n
                    avg_t = sum(x[1] for x in ev) / n
                    avg_bps = sum(x[2] for x in ev) / n
                    net_bps = avg_bps - rt_fee
                else:
                    hits = 0
                    hit_rate = 0.0
                    avg_t = 0.0
                    avg_bps = 0.0
                    net_bps = 0.0
                rows.append(
                    {
                        "horizon_ms": h,
                        "evaluated": n,
                        "pending": len(self._pending[h]),
                        "hits": hits,
                        "hit_rate_pct": round(hit_rate, 1),
                        "mean_markout_ticks": round(avg_t, 2),
                        "mean_markout_bps": round(avg_bps, 3),
                        "net_after_fee_bps": round(net_bps, 3),
                    }
                )
            return {
                "total_calls": self._total_calls,
                "dir_calls": self._dir_calls,
                "horizons": rows,
            }