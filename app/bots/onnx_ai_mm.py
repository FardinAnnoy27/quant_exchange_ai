from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from app.bots.avellaneda_stoikov import AvellanedaStoikovMM
from app.core.config import BOT_ACCOUNT_ID
from app.core.metrics import compute_micro_price_and_obi

DEFAULT_MODEL_PATH = Path("models") / "obi_alpha.onnx"


class OnnxAiMM(AvellanedaStoikovMM):
    """Tier 3 AI MM: Avellaneda-Stoikov backbone + calibrated ONNX jump predictor.

    Loads TRAIN class priors and VAL per-side defense quantiles from
    `obi_alpha_meta.json` (adjacent to the .onnx file) so alpha stays centered
    at 0 during calm markets and bid/ask crash protection triggers symmetrically.
    """

    tier_key = "onnx_ai"
    display_name = "AI (ONNX)"

    def __init__(
        self,
        account_id: int = BOT_ACCOUNT_ID,
        order_qty: int = 8,
        max_position: int = 150,
        model_path: Optional[str | Path] = None,
        alpha_skew_scale: float = 3.2,
        widen_prob: float = 0.48,
        pull_prob: float = 0.62,
        quote_interval_ns: int = 100_000_000,
    ) -> None:
        super().__init__(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
            quote_interval_ns=quote_interval_ns,
        )
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.alpha_skew_scale = alpha_skew_scale
        self.prior_down = 1.0 / 3.0
        self.prior_up = 1.0 / 3.0
        self.widen_down = widen_prob
        self.pull_down = pull_prob
        self.widen_up = widen_prob
        self.pull_up = pull_prob
        self._session = None
        self._input_name: Optional[str] = None
        self._prob_output_idx: int = 1
        self.model_loaded = False
        self._load_model()

    def _load_calibration(self) -> None:
        meta_path = self.model_path.with_name(f"{self.model_path.stem}_meta.json")
        if not meta_path.exists():
            return
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return
        priors = meta.get("class_priors_train")
        if isinstance(priors, list) and len(priors) == 3:
            self.prior_down = float(priors[0])
            self.prior_up = float(priors[2])
        th = meta.get("thresholds")
        if isinstance(th, dict):
            self.widen_down = float(th.get("widen_down", self.widen_down))
            self.pull_down = float(th.get("pull_down", self.pull_down))
            self.widen_up = float(th.get("widen_up", self.widen_up))
            self.pull_up = float(th.get("pull_up", self.pull_up))

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.model_loaded = False
            return
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._session = sess
        self._input_name = sess.get_inputs()[0].name
        outputs = sess.get_outputs()
        self._prob_output_idx = 1 if len(outputs) >= 2 else 0
        self._load_calibration()
        self.model_loaded = True

    def _predict_probs(self, feats: np.ndarray) -> Tuple[np.ndarray, float]:
        assert self._session is not None and self._input_name is not None
        x = feats.reshape(1, -1).astype(np.float32, copy=False)
        t0 = time.perf_counter_ns()
        outs = self._session.run(None, {self._input_name: x})
        infer_us = (time.perf_counter_ns() - t0) / 1000.0
        raw = outs[self._prob_output_idx]
        if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], dict):
            d = raw[0]
            probs = np.array([d.get(0, 0.33), d.get(1, 0.34), d.get(2, 0.33)], dtype=np.float32)
        else:
            probs = np.asarray(raw, dtype=np.float32).reshape(-1)
        if probs.shape[0] != 3:
            probs = np.array([0.33, 0.34, 0.33], dtype=np.float32)
        return probs, infer_us

    def compute_quotes(
        self,
        view: dict,
        hud: dict,
        pos: int,
    ) -> Tuple[Optional[int], Optional[int], int, int, Dict[str, object]]:
        bids = view["bids"]
        asks = view["asks"]
        micro, _ = compute_micro_price_and_obi(bids, asks, levels=3)
        reservation, half_spread, inv_skew, sigma, obi, feats = self._compute_as_params(view, hud, pos)
        bid_qty, ask_qty = self._skewed_sizes(pos)

        if not self.model_loaded or feats is None:
            bid_px = int(math.floor(reservation - half_spread))
            ask_px = int(math.ceil(reservation + half_spread))
            return (
                bid_px,
                ask_px,
                bid_qty,
                ask_qty,
                {
                    "micro_price": micro,
                    "obi": obi,
                    "skew_ticks": inv_skew,
                    "sigma": sigma,
                    "reservation_price": reservation,
                    "half_spread": half_spread,
                    "defense": "FALLBACK A-S",
                },
            )

        probs, infer_us = self._predict_probs(feats)
        p_down, p_flat, p_up = float(probs[0]), float(probs[1]), float(probs[2])
        # Prior-centered directional alpha removes quiet-regime phantom skew
        alpha = (p_up - self.prior_up) - (p_down - self.prior_down)
        ai_skew = self.alpha_skew_scale * alpha
        total_skew = inv_skew + ai_skew
        adj_res = reservation + ai_skew

        bid_px: Optional[int] = int(math.floor(adj_res - half_spread))
        ask_px: Optional[int] = int(math.ceil(adj_res + half_spread))
        defense = "NORMAL"

        down_hit_pull = p_down >= self.pull_down
        up_hit_pull = p_up >= self.pull_up
        if down_hit_pull and up_hit_pull:
            bid_px = int(math.floor(adj_res - half_spread - 3.0))
            ask_px = int(math.ceil(adj_res + half_spread + 3.0))
            defense = "WIDEN BOTH (VOL)"
        elif down_hit_pull:
            bid_px = None
            ask_px = int(math.ceil(adj_res + max(1.0, half_spread - 0.5)))
            defense = "PULL BID (TOX ↓)"
        elif up_hit_pull:
            ask_px = None
            bid_px = int(math.floor(adj_res - max(1.0, half_spread - 0.5)))
            defense = "PULL ASK (TOX ↑)"
        else:
            if p_down >= self.widen_down:
                bid_px = int(math.floor(adj_res - half_spread - 3.0))
                defense = "WIDEN BID ↓"
            if p_up >= self.widen_up:
                ask_px = int(math.ceil(adj_res + half_spread + 3.0))
                defense = "WIDEN BOTH" if defense != "NORMAL" else "WIDEN ASK ↑"

        return (
            bid_px,
            ask_px,
            bid_qty,
            ask_qty,
            {
                "micro_price": micro,
                "obi": obi,
                "skew_ticks": total_skew,
                "sigma": sigma,
                "reservation_price": adj_res,
                "half_spread": half_spread,
                "alpha": alpha,
                "probs": (p_down, p_flat, p_up),
                "infer_us": infer_us,
                "defense": defense,
            },
        )