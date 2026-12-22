from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import quant_engine

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.bots.features import FEATURE_NAMES, FeatureExtractor
from app.core.config import INITIAL_MID_TICKS, MAKER_FEE_BPS, TAKER_FEE_BPS

STEP_MS = 50
HORIZON_STEPS = 8  # 8 * 50ms = 400ms forward horizon
LABEL_TAU_TICKS = 2.0  # <= -2 => DOWN(0), (-2,+2) => FLAT(1), >= +2 => UP(2)
EPISODE_MS = 28_000
WARMUP_STEPS = 25


def _inject_regime_events(sim: quant_engine.MarketSimulator, regime: str, step_idx: int, seed: int) -> None:
    if regime == "normal":
        if step_idx in (160, 360):
            side = "bid" if (seed + step_idx) % 2 == 0 else "ask"
            sim.inject_whale_sweep(side=side, qty=220)
    elif regime == "toxic":
        if step_idx == 100:
            sim.inject_toxic_flow(side="ask" if seed % 2 == 0 else "bid", duration_ms=3_000, intensity=4)
        elif step_idx == 240:
            sim.inject_toxic_flow(side="bid" if seed % 2 == 0 else "ask", duration_ms=3_000, intensity=5)
        elif step_idx == 380:
            sim.inject_whale_sweep(side="ask" if seed % 3 == 0 else "bid", qty=360)
    elif regime == "flash_crash":
        if step_idx == 140:
            sim.inject_flash_crash(drop_ticks=85, sweep_qty=480)
        elif step_idx == 300:
            sim.inject_spread_shock(extra_spread_ticks=10, duration_ms=2_000)
        elif step_idx == 400:
            sim.inject_whale_sweep(side="bid", qty=380)
    elif regime == "high_latency":
        if step_idx == 80:
            sim.inject_latency_spike(extra_ms=110, duration_ms=4_000)
        elif step_idx == 220:
            sim.inject_spread_shock(extra_spread_ticks=8, duration_ms=2_500)
            sim.inject_toxic_flow(side="ask" if seed % 2 == 0 else "bid", duration_ms=2_000, intensity=3)
        elif step_idx == 380:
            sim.inject_flash_crash(drop_ticks=60, sweep_qty=320)


def collect_episode(seed: int, regime: str, episode_ms: int = EPISODE_MS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sim = quant_engine.MarketSimulator(
        seed=seed,
        maker_fee_bps=MAKER_FEE_BPS,
        taker_fee_bps=TAKER_FEE_BPS,
        initial_mid_ticks=INITIAL_MID_TICKS,
    )
    sim.register_bot(
        account_id=100,
        initial_cash_dollars=100_000.0,
        initial_shares=500,
        submit_latency_ms=15,
        cancel_latency_ms=10,
        market_data_delay_ms=10,
        jitter_ms=0,
    )
    extractor = FeatureExtractor()
    n_steps = episode_ms // STEP_MS

    feat_buf: List[np.ndarray] = []
    mid_buf: List[float] = []

    for i in range(n_steps):
        _inject_regime_events(sim, regime, i, seed)
        sim.step(STEP_MS)
        view = sim.bot_market_view(100)
        hud = sim.hud_snapshot(bot_id=100, depth=12, tape_limit=90, candle_limit=1, history_limit=1)
        x = extractor.extract(view, hud.get("tape"))
        if i < WARMUP_STEPS or x is None:
            continue
        bids = view.get("bids") or []
        asks = view.get("asks") or []
        if not bids or not asks:
            continue
        mid = 0.5 * (float(bids[0][0]) + float(asks[0][0]))
        feat_buf.append(x)
        mid_buf.append(mid)

    n = len(feat_buf) - HORIZON_STEPS
    if n <= 0:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    X = np.stack(feat_buf[:n], axis=0).astype(np.float32)
    future_delta = np.array(
        [mid_buf[i + HORIZON_STEPS] - mid_buf[i] for i in range(n)], dtype=np.float32
    )
    y = np.where(future_delta <= -LABEL_TAU_TICKS, 0, np.where(future_delta >= LABEL_TAU_TICKS, 2, 1)).astype(np.int64)
    return X, y, future_delta


def build_split(specs: List[Tuple[int, str]], label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ds = [], [], []
    for seed, regime in specs:
        x, y, d = collect_episode(seed, regime)
        xs.append(x)
        ys.append(y)
        ds.append(d)
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    d = np.concatenate(ds, axis=0)
    counts = np.bincount(y, minlength=3).tolist()
    print(f"[{label}] episodes={len(specs)} rows={len(y):,} class_counts(DOWN/FLAT/UP)={counts}")
    return X, y, d


def main() -> None:
    regimes = ["normal", "toxic", "flash_crash", "high_latency"]
    # Strictly disjoint episode seeds across train / val / test (zero leakage)
    train_specs = [(1000 + i, regimes[i % 4]) for i in range(28)]
    val_specs = [(5000 + i, regimes[i % 4]) for i in range(8)]
    test_specs = [(9000 + i, regimes[i % 4]) for i in range(8)]

    print("=== BUILDING PHASE 4 ZERO-LEAKAGE DATASET ===")
    X_tr, y_tr, d_tr = build_split(train_specs, "TRAIN")
    X_va, y_va, d_va = build_split(val_specs, "VAL")
    X_te, y_te, d_te = build_split(test_specs, "TEST")

    out_dir = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase4_dataset.npz"
    np.savez_compressed(
        out_path,
        X_train=X_tr,
        y_train=y_tr,
        d_train=d_tr,
        X_val=X_va,
        y_val=y_va,
        d_val=d_va,
        X_test=X_te,
        y_test=y_te,
        d_test=d_te,
        feature_names=np.array(FEATURE_NAMES),
    )
    meta = {
        "feature_names": list(FEATURE_NAMES),
        "step_ms": STEP_MS,
        "horizon_ms": STEP_MS * HORIZON_STEPS,
        "label_tau_ticks": LABEL_TAU_TICKS,
        "train_episodes": len(train_specs),
        "val_episodes": len(val_specs),
        "test_episodes": len(test_specs),
        "train_rows": int(len(y_tr)),
        "val_rows": int(len(y_va)),
        "test_rows": int(len(y_te)),
    }
    (out_dir / "phase4_dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved dataset -> {out_path}")


if __name__ == "__main__":
    main()