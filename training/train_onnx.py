from __future__ import annotations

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


def _eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    ll = float(log_loss(y_true, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1, 2]))
    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro"))
    # Directional precision/recall on non-flat predicted moves
    dir_mask = preds != 1
    dir_prec = float(np.mean(preds[dir_mask] == y_true[dir_mask])) if np.any(dir_mask) else 0.0
    return {"log_loss": ll, "acc": acc, "macro_f1": f1, "dir_precision": dir_prec}


def _export_and_verify_onnx(model, n_features: int, X_check: np.ndarray) -> Tuple[bytes, float]:
    initial_type = [("features", FloatTensorType([None, n_features]))]
    if isinstance(model, Pipeline):
        final_step = model.steps[-1][1]
        options = {id(final_step): {"zipmap": False}}
    else:
        options = {id(model): {"zipmap": False}}

    onx = convert_sklearn(model, initial_types=initial_type, options=options, target_opset=17)
    blob = onx.SerializeToString()

    sess = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sk_probs = np.asarray(model.predict_proba(X_check), dtype=np.float32)
    ox_outs = sess.run(None, {in_name: X_check.astype(np.float32)})
    ox_probs = np.asarray(ox_outs[1] if len(ox_outs) >= 2 else ox_outs[0], dtype=np.float32)
    max_diff = float(np.max(np.abs(sk_probs - ox_probs)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity diff too large: {max_diff:.6f}")
    return blob, max_diff


def _bench_onnx_latency(model_path: Path, n_features: int, n_iters: int = 2000) -> Tuple[float, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    sample = np.zeros((1, n_features), dtype=np.float32)
    for _ in range(100):
        sess.run(None, {in_name: sample})
    times_us = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter_ns()
        sess.run(None, {in_name: sample})
        times_us[i] = (time.perf_counter_ns() - t0) / 1000.0
    return float(np.percentile(times_us, 50)), float(np.percentile(times_us, 99))


def main() -> None:
    ds_path = ROOT / "data" / "phase4_dataset.npz"
    meta_path = ROOT / "data" / "phase4_dataset_meta.json"
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found: {ds_path}. Run training/build_dataset.py first.")

    data = np.load(ds_path)
    ds_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    n_features = X_tr.shape[1]

    candidates = [
        (
            "logreg",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.4, max_iter=600))]),
        ),
        (
            "mlp_32_16",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(32, 16),
                            alpha=1e-2,
                            batch_size=256,
                            max_iter=120,
                            early_stopping=True,
                            validation_fraction=0.1,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
        (
            "gbdt_80_d3",
            GradientBoostingClassifier(
                n_estimators=80,
                max_depth=3,
                learning_rate=0.07,
                subsample=0.85,
                random_state=42,
            ),
        ),
    ]

    print("=== PHASE 4 ONNX MODEL SELECTION (STRICT DISJOINT SEED SPLIT) ===")
    results: List[Dict[str, object]] = []
    best_entry: Dict[str, object] | None = None

    for name, model in candidates:
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        va_probs = model.predict_proba(X_va)
        te_probs = model.predict_proba(X_te)
        va_m = _eval_metrics(y_va, va_probs)
        te_m = _eval_metrics(y_te, te_probs)

        try:
            blob, max_diff = _export_and_verify_onnx(model, n_features, X_va[:256])
            onnx_ok = True
            err_msg = ""
        except Exception as exc:
            blob = b""
            max_diff = -1.0
            onnx_ok = False
            err_msg = str(exc)

        print(
            f"- {name:<12} fit={fit_s:4.1f}s | VAL ll={va_m['log_loss']:.4f} acc={va_m['acc']:.3f} f1={va_m['macro_f1']:.3f} "
            f"| TEST ll={te_m['log_loss']:.4f} acc={te_m['acc']:.3f} f1={te_m['macro_f1']:.3f} dirP={te_m['dir_precision']:.3f} "
            f"| ONNX={'OK (' + format(max_diff, '.2e') + ')' if onnx_ok else 'FAIL: ' + err_msg}"
        )
        entry = {
            "name": name,
            "fit_s": fit_s,
            "val": va_m,
            "test": te_m,
            "onnx_ok": onnx_ok,
            "max_diff": max_diff,
            "blob": blob,
        }
        results.append(entry)
        if onnx_ok and (best_entry is None or va_m["log_loss"] < best_entry["val"]["log_loss"]):
            best_entry = entry

    if best_entry is None:
        raise RuntimeError("No candidate exported cleanly to ONNX!")

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "obi_alpha.onnx"
    onnx_path.write_bytes(best_entry["blob"])
    p50_us, p99_us = _bench_onnx_latency(onnx_path, n_features)

    # Check class probabilities distribution on test set for calibration note
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    test_probs = np.asarray(sess.run(None, {in_name: X_te.astype(np.float32)})[1], dtype=np.float32)
    q90_down = float(np.quantile(test_probs[:, 0], 0.90))
    q90_up = float(np.quantile(test_probs[:, 2], 0.90))

    meta_out = {
        "selected_model": best_entry["name"],
        "feature_names": list(FEATURE_NAMES),
        "horizon_ms": ds_meta["horizon_ms"],
        "label_tau_ticks": ds_meta["label_tau_ticks"],
        "val_metrics": best_entry["val"],
        "test_metrics": best_entry["test"],
        "onnx_parity_max_abs_diff": best_entry["max_diff"],
        "onnx_cpu_p50_us": round(p50_us, 2),
        "onnx_cpu_p99_us": round(p99_us, 2),
        "test_p_down_q90": round(q90_down, 3),
        "test_p_up_q90": round(q90_up, 3),
    }
    (models_dir / "obi_alpha_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    # Auto-generate honest MODEL_CARD.md
    rows_md = []
    for r in results:
        rows_md.append(
            f"| `{r['name']}` | {r['val']['log_loss']:.4f} | {r['val']['acc']:.3f} | {r['val']['macro_f1']:.3f} "
            f"| {r['test']['log_loss']:.4f} | {r['test']['acc']:.3f} | {r['test']['macro_f1']:.3f} "
            f"| {r['test']['dir_precision']:.3f} | {'PASS' if r['onnx_ok'] else 'FAIL'} |"
        )
    tr_cnt = np.bincount(y_tr, minlength=3).tolist()
    te_cnt = np.bincount(y_te, minlength=3).tolist()

    card = f"""# Model Card — `obi_alpha.onnx` (Phase 4)

## Overview
* **Selected model:** `{best_entry['name']}` (exported via `skl2onnx`, verified in `onnxruntime`)
* **Task:** 3-class short-horizon mid-price direction (`DOWN=0`, `FLAT=1`, `UP=2`) over **{ds_meta['horizon_ms']} ms** with threshold `±{ds_meta['label_tau_ticks']:.1f}` ticks.
* **Leakage control:** Features use strictly delayed `bot_market_view` L2 snapshots and tape prints with `timestamp_ns <= view["timestamp_ns"]`. Train, validation, and test sets use **disjoint episode seeds** (`1000..`, `5000..`, `9000..`) across 4 regimes (`normal`, `toxic`, `flash_crash`, `high_latency`).

## Dataset Summary
* Train: **{ds_meta['train_rows']:,}** rows ({ds_meta['train_episodes']} episodes) — `[DOWN, FLAT, UP] = {tr_cnt}`
* Val: **{ds_meta['val_rows']:,}** rows ({ds_meta['val_episodes']} episodes)
* Test: **{ds_meta['test_rows']:,}** rows ({ds_meta['test_episodes']} episodes) — `[DOWN, FLAT, UP] = {te_cnt}`
* Features (`{len(FEATURE_NAMES)}`): `{', '.join(FEATURE_NAMES)}`

## Candidate Comparison
| Model | Val LogLoss | Val Acc | Val Macro-F1 | Test LogLoss | Test Acc | Test Macro-F1 | Test Dir. Prec. | ONNX |
|---|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(rows_md)}

## Production Runtime Verification
* **ONNX Parity (`sklearn` vs `onnxruntime`):** max abs prob diff = `{best_entry['max_diff']:.2e}`
* **CPU Single-Row Latency (`intra_op=1`):** `p50 = {p50_us:.1f} µs` · `p99 = {p99_us:.1f} µs`
* **Test 90th-percentile probabilities:** `P(DOWN) q90 = {q90_down:.3f}`, `P(UP) q90 = {q90_up:.3f}`

## Limitations
* Trained on synthetic multi-agent CLOB regimes generated by `engine-rs`; live exchange microstructure requires retraining on real L2 WebSocket feeds (Phase 5).
* High latency spikes (`+120ms`) reduce short-horizon alpha decay margin; always evaluate alongside **Ex-Rebate PnL** and **500ms Markout** in the A/B Arena.
"""
    (ROOT / "MODEL_CARD.md").write_text(card, encoding="utf-8")
    print(f"\nSelected: {best_entry['name']} -> {onnx_path}")
    print(f"ONNX CPU latency: p50={p50_us:.1f} us, p99={p99_us:.1f} us | parity diff={best_entry['max_diff']:.2e}")
    print(f"Test q90 probs: P(DOWN)={q90_down:.3f}, P(UP)={q90_up:.3f}")
    print(f"Generated -> {ROOT / 'MODEL_CARD.md'}")


if __name__ == "__main__":
    main()