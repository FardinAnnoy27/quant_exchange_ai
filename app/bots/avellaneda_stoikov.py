from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from app.bots.base import BaseMarketMaker
from app.bots.features import FeatureExtractor
from app.core.config import BOT_ACCOUNT_ID
from app.core.metrics import compute_micro_price_and_obi


class AvellanedaStoikovMM(BaseMarketMaker):
    """Tier 2 Analytical MM: Avellaneda-Stoikov reservation price & volatility-scaled spread.

    r(s, q, sigma) = s - q * gamma * sigma^2 * tau
    delta*         = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / kappa)
    """

    tier_key = "avellaneda_stoikov"
    display_name = "Avellaneda-Stoikov"

    def __init__(
        self,
        account_id: int = BOT_ACCOUNT_ID,
        order_qty: int = 8,
        max_position: int = 150,
        gamma: float = 0.012,
        kappa: float = 0.90,
        tau: float = 1.0,
        quote_interval_ns: int = 100_000_000,
    ) -> None:
        super().__init__(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
            quote_interval_ns=quote_interval_ns,
        )
        self.gamma = gamma
        self.kappa = kappa
        self.tau = tau
        self.extractor = FeatureExtractor()

    def reset(self) -> None:
        super().reset()
        self.extractor.reset()

    def _compute_as_params(
        self, view: dict, hud: dict, pos: int
    ) -> Tuple[float, float, float, float, float, Optional[object]]:
        bids = view["bids"]
        asks = view["asks"]
        mid = 0.5 * (int(bids[0][0]) + int(asks[0][0]))
        micro, obi = compute_micro_price_and_obi(bids, asks, levels=3)
        feats = self.extractor.extract(view, hud.get("tape"))
        sigma = float(feats[11]) if feats is not None else 1.8
        sigma = max(0.8, min(12.0, sigma))

        s = mid if micro is None else (0.65 * mid + 0.35 * micro)
        var_term = self.gamma * (sigma * sigma) * self.tau
        inv_skew = max(-12.0, min(12.0, -float(pos) * var_term))
        reservation = s + inv_skew

        opt_spread = var_term + (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        vol_buffer = 0.15 * max(0.0, sigma - 2.2)
        half_spread = max(1.0, 0.5 * opt_spread + vol_buffer)
        return reservation, half_spread, inv_skew, sigma, obi, feats

    def _skewed_sizes(self, pos: int) -> Tuple[int, int]:
        ratio = abs(pos) / float(max(1, self.max_position))
        if ratio < 0.45:
            return self.order_qty, self.order_qty
        reduced = max(2, int(round(self.order_qty * max(0.35, 1.0 - 0.65 * ratio))))
        if pos > 0:
            return reduced, self.order_qty
        return self.order_qty, reduced

    def compute_quotes(
        self,
        view: dict,
        hud: dict,
        pos: int,
    ) -> Tuple[Optional[int], Optional[int], int, int, Dict[str, object]]:
        bids = view["bids"]
        asks = view["asks"]
        micro, _ = compute_micro_price_and_obi(bids, asks, levels=3)
        reservation, half_spread, inv_skew, sigma, obi, _ = self._compute_as_params(view, hud, pos)
        bid_qty, ask_qty = self._skewed_sizes(pos)

        bid_px = int(math.floor(reservation - half_spread))
        ask_px = int(math.ceil(reservation + half_spread))
        defense = "INV SKEW" if abs(inv_skew) >= 1.5 else "BALANCED"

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
                "defense": defense,
            },
        )