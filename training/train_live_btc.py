from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.experimental")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.bots.features import FEATURE_NAMES

NS_PER_MS = 1_000_000


def load_recorded_csvs(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(data_dir.glob("btcusdt_*.csv"))
    if not files:
        raise FileNotFoundError(f"No recorded CSV files found in {data_dir}. Start recording in LIVE LAB first.")
    ts_list: List[int] = []
    mid_list: List[float] = []
    feat_list: List[List[float]] = []

    for fp in files:
        with fp.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    ts = int(row["ts_ns"])
                    mid = float(row["mid_ticks"])
                    vec = [float(row[name]) for name in FEATURE_NAMES]
                except Exception:
                    continue
                if mid <= 0.0 or not np.all(np.isfinite(vec)):
                    continue
                ts_list.append(ts)
                mid_list.append(mid)
                feat_list.append(vec)

    if not feat_list:
        raise RuntimeError(f"Recorded CSV files in {data_dir} contain 0 valid rows.")

    order = np.argsort(np.array(ts_list, dtype=np.int64), kind="mergesort")
    ts_arr = np.array(ts_list, dtype=np.int64)[order]
    mid_arr = np.array(mid_list, dtype=np.float64)[order]
    X_arr = np.array(feat_list, dtype=np.float32)[order]
    return ts_arr, mid_arr, X_arr


def downsample_time_grid(
    ts_arr: np.ndarray,
    mid_arr: np.ndarray,
    X_arr: np.ndarray,
    bucket_ms: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the latest observation per fixed time bucket to reduce burst overlap."""
    b_ms = int(bucket_ms)
    if b_ms <= 0 or len(ts_arr) == 0:
        return ts_arr, mid_arr, X_arr
    bucket_ns = b_ms * NS_PER_MS
    buckets = ts_arr // bucket_ns
    keep = np.empty(len(buckets), dtype=bool)
    keep[:-1] = buckets[:-1] != buckets[1:]
    keep[-1] = True
    return ts_arr[keep], mid_arr[keep], X_arr[keep]


def build_forward_labels(
    ts_arr: np.ndarray,
    mid_arr: np.ndarray,
    X_arr: np.ndarray,
    horizon_ms: int,
    tau_bps: float,
    bucket_ms: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h_ns = int(horizon_ms) * NS_PER_MS
    max_slack_ns = max(int(h_ns * 0.75), int(max(0, bucket_ms)) * NS_PER_MS)
    targets = ts_arr + h_ns
    idxs = np.searchsorted(ts_arr, targets, side="left")

    valid_idx = []
    valid_y = []
    valid_bps = []
    for i, j in enumerate(idxs):
        if j >= len(ts_arr):
            continue
        if (ts_arr[j] - targets[i]) > max_slack_ns:
            continue
        ret_bps = ((mid_arr[j] - mid_arr[i]) / mid_arr[i]) * 10_000.0
        lbl = 0 if ret_bps <= -tau_bps else (2 if ret_bps >= tau_bps else 1)
        valid_idx.append(i)
        valid_y.append(lbl)
        valid_bps.append(ret_bps)

    vi = np.array(valid_idx, dtype=np.int64)
    return ts_arr[vi], X_arr[vi], np.array(valid_y, dtype=np.int64), np.array(valid_bps, dtype=np.float32)


def chronological_purged_split(
    ts_arr: np.ndarray, X: np.ndarray, y: np.ndarray, horizon_ms: int
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    h_ns = int(horizon_ms) * NS_PER_MS
    cut1 = int(n * 0.70)
    cut2 = int(n * 0.85)
    t_b1 = ts_arr[cut1]
    t_b2 = ts_arr[cut2]

    tr_mask = ts_arr < (t_b1 - h_ns)
    va_mask = (ts_arr >= t_b1) & (ts_arr < (t_b2 - h_ns))
    te_mask = ts_arr >= t_b2
    return (X[tr_mask], y[tr_mask]), (X[va_mask], y[va_mask]), (X[te_mask], y[te_mask])


def _export_onnx(model, n_features: int, X_check: np.ndarray) -> Tuple[bytes, float]:
    initial_type = [("features", FloatTensorType([None, n_features]))]
    final = model.steps[-1][1] if isinstance(model, Pipeline) else model
    options = {id(final): {"zipmap": False}}
    onx = convert_sklearn(model, initial_types=initial_type, options=options, target_opset=17)
    blob = onx.SerializeToString()

    sess = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sk_probs = np.asarray(model.predict_proba(X_check), dtype=np.float32)
    ox_probs = np.asarray(sess.run(None, {in_name: X_check.astype(np.float32)})[1], dtype=np.float32)
    diff = float(np.max(np.abs(sk_probs - ox_probs)))
    if diff > 1e-3:
        raise RuntimeError(f"ONNX parity diff too large: {diff:.6f}")
    return blob, diff


def train_from_dir(
    data_dir: Path,
    out_model: Path,
    horizon_ms: int = 2000,
    tau_bps: float = 1.0,
    min_rows: int = 200,
    resample_ms: int = 0,
) -> Dict[str, object]:
    ts_raw, mid_raw, X_raw = load_recorded_csvs(data_dir)
    raw_rows = int(len(ts_raw))
    ts_s, mid_s, X_s = downsample_time_grid(ts_raw, mid_raw, X_raw, bucket_ms=resample_ms)
    sampled_rows = int(len(ts_s))

    ts_l, X_l, y_l, bps_l = build_forward_labels(
        ts_s, mid_s, X_s, horizon_ms=horizon_ms, tau_bps=tau_bps, bucket_ms=resample_ms
    )
    if len(y_l) < min_rows:
        hint = (
            f"after {resample_ms}ms downsampling ({sampled_rows} buckets from {raw_rows} raw ticks). "
            "Record longer (~4+ mins for 1s grid) or pick 500ms/250ms resample."
            if resample_ms > 0
            else "Record longer in LIVE LAB."
        )
        raise RuntimeError(f"Need at least {min_rows} labeled rows, found {len(y_l)} {hint}")

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = chronological_purged_split(ts_l, X_l, y_l, horizon_ms=horizon_ms)
    if len(y_tr) < 50 or len(y_va) < 15 or len(y_te) < 15:
        raise RuntimeError(f"Insufficient purged split sizes: train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}")
    if len(np.unique(y_tr)) < 3:
        raise RuntimeError(f"Training split lacks all 3 classes: unique={np.unique(y_tr).tolist()} (try smaller --tau-bps)")

    tr_counts = np.bincount(y_tr, minlength=3)
    va_counts = np.bincount(y_va, minlength=3)
    te_counts = np.bincount(y_te, minlength=3)
    tr_maj_cls = int(np.argmax(tr_counts))
    test_maj_share = float(te_counts.max() / len(y_te))
    train_maj_on_test = float(np.mean(y_te == tr_maj_cls))

    candidates = [
        ("logreg", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(alpha=2.5, max_iter=600))])),
        (
            "mlp_32_16",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=120, early_stopping=True, random_state=42)),
                ]
            ),
        ),
        ("gbdt_60_d3", GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.07, random_state=42)),
    ]

    best = None
    for name, model in candidates:
        try:
            model.fit(X_tr, y_tr)
            va_p = np.clip(model.predict_proba(X_va), 1e-6, 1.0 - 1e-6)
            te_p = np.clip(model.predict_proba(X_te), 1e-6, 1.0 - 1e-6)
            va_ll = float(log_loss(y_va, va_p, labels=[0, 1, 2]))
            te_ll = float(log_loss(y_te, te_p, labels=[0, 1, 2]))
            te_acc = float(accuracy_score(y_te, np.argmax(te_p, axis=1)))
            te_f1 = float(f1_score(y_te, np.argmax(te_p, axis=1), average="macro", zero_division=0))
            blob, diff = _export_onnx(model, X_tr.shape[1], X_va[: min(128, len(X_va))])
            entry = {
                "name": name,
                "va_ll": va_ll,
                "te_ll": te_ll,
                "te_acc": te_acc,
                "te_f1": te_f1,
                "diff": diff,
                "blob": blob,
            }
            if best is None or va_ll < best["va_ll"]:
                best = entry
        except Exception:
            continue

    if best is None:
        raise RuntimeError("All candidate models failed training or ONNX export.")

    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_model.write_bytes(best["blob"])

    priors = (tr_counts.astype(np.float64) / float(tr_counts.sum())).tolist()
    sess = ort.InferenceSession(str(out_model), providers=["CPUExecutionProvider"])
    va_probs = np.asarray(sess.run(None, {sess.get_inputs()[0].name: X_va.astype(np.float32)})[1], dtype=np.float32)

    wd = float(np.clip(np.quantile(va_probs[:, 0], 0.87), 0.35, 0.78))
    pd = float(np.clip(max(wd + 0.04, np.quantile(va_probs[:, 0], 0.92)), 0.42, 0.88))
    wu = float(np.clip(np.quantile(va_probs[:, 2], 0.87), 0.35, 0.78))
    pu = float(np.clip(max(wu + 0.04, np.quantile(va_probs[:, 2], 0.92)), 0.42, 0.88))

    edge_vs_maj = float(best["te_acc"] - test_maj_share)
    meta = {
        "training_source": "real_btcusdt_l2",
        "selected_model": best["name"],
        "resample_ms": int(resample_ms),
        "raw_rows": raw_rows,
        "sampled_rows": sampled_rows,
        "horizon_ms": int(horizon_ms),
        "tau_bps": float(tau_bps),
        "bps_std": round(float(np.std(bps_l)), 3),
        "bps_abs_median": round(float(np.median(np.abs(bps_l))), 3),
        "train_rows": int(len(y_tr)),
        "val_rows": int(len(y_va)),
        "test_rows": int(len(y_te)),
        "class_counts": {
            "train": [int(x) for x in tr_counts],
            "val": [int(x) for x in va_counts],
            "test": [int(x) for x in te_counts],
        },
        "majority_baseline": {
            "test_maj_share": round(test_maj_share, 4),
            "train_maj_on_test": round(train_maj_on_test, 4),
        },
        "test_metrics": {
            "log_loss": round(best["te_ll"], 4),
            "acc": round(best["te_acc"], 4),
            "macro_f1": round(best["te_f1"], 4),
            "edge_vs_maj": round(edge_vs_maj, 4),
        },
        "onnx_parity_max_abs_diff": best["diff"],
        "class_priors_train": [round(p, 5) for p in priors],
        "thresholds": {"widen_down": round(wd, 4), "pull_down": round(pd, 4), "widen_up": round(wu, 4), "pull_up": round(pu, 4)},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = out_model.with_name(f"{out_model.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real-data BTCUSDT ONNX model from recorded L2 CSVs.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "live_recordings")
    parser.add_argument("--out-model", type=Path, default=ROOT / "models" / "obi_alpha_btc_live.onnx")
    parser.add_argument("--horizon-ms", type=int, default=2000)
    parser.add_argument("--tau-bps", type=float, default=1.0)
    parser.add_argument("--resample-ms", type=int, default=1000)
    parser.add_argument("--min-rows", type=int, default=200)
    args = parser.parse_args()

    meta = train_from_dir(
        args.data_dir,
        args.out_model,
        horizon_ms=args.horizon_ms,
        tau_bps=args.tau_bps,
        min_rows=args.min_rows,
        resample_ms=args.resample_ms,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()