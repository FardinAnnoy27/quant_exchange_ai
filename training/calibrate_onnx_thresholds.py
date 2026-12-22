from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
ds = np.load(ROOT / "data" / "phase4_dataset.npz")
y_tr = ds["y_train"]
X_va = ds["X_val"].astype(np.float32)
X_te = ds["X_test"].astype(np.float32)

meta_path = ROOT / "models" / "obi_alpha_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))

# Strict TRAIN class priors
counts = np.bincount(y_tr, minlength=3).astype(np.float64)
priors = (counts / counts.sum()).tolist()

# Strict VAL probability quantiles (never fit thresholds on TEST)
sess = ort.InferenceSession(str(ROOT / "models" / "obi_alpha.onnx"), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
va_probs = np.asarray(sess.run(None, {in_name: X_va})[1], dtype=np.float32)
te_probs = np.asarray(sess.run(None, {in_name: X_te})[1], dtype=np.float32)

widen_down = float(np.clip(np.quantile(va_probs[:, 0], 0.87), 0.38, 0.70))
pull_down = float(np.clip(max(widen_down + 0.04, np.quantile(va_probs[:, 0], 0.92)), 0.45, 0.85))
widen_up = float(np.clip(np.quantile(va_probs[:, 2], 0.87), 0.46, 0.78))
pull_up = float(np.clip(max(widen_up + 0.04, np.quantile(va_probs[:, 2], 0.92)), 0.55, 0.88))

meta["class_priors_train"] = [round(p, 5) for p in priors]
meta["calibration_source"] = "TRAIN priors + VAL quantiles (zero test leakage)"
meta["thresholds"] = {
    "widen_down": round(widen_down, 4),
    "pull_down": round(pull_down, 4),
    "widen_up": round(widen_up, 4),
    "pull_up": round(pull_up, 4),
}
meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("=== PHASE 4.1 CALIBRATION SUMMARY ===")
print(f"TRAIN priors [DOWN, FLAT, UP]: {[round(p, 4) for p in priors]}")
print(f"VAL thresholds -> DOWN widen={widen_down:.3f} pull={pull_down:.3f} | UP widen={widen_up:.3f} pull={pull_up:.3f}")
for lbl, probs in (("VAL ", va_probs), ("TEST", te_probs)):
    wd = float(np.mean(probs[:, 0] >= widen_down) * 100.0)
    pd = float(np.mean(probs[:, 0] >= pull_down) * 100.0)
    wu = float(np.mean(probs[:, 2] >= widen_up) * 100.0)
    pu = float(np.mean(probs[:, 2] >= pull_up) * 100.0)
    print(f"{lbl} trigger rates -> BID widen={wd:4.1f}% pull={pd:4.1f}% | ASK widen={wu:4.1f}% pull={pu:4.1f}%")