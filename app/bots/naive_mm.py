from __future__ import annotations

from typing import Dict, Optional, Tuple

from app.bots.base import BaseMarketMaker
from app.core.config import BOT_ACCOUNT_ID
from app.core.metrics import compute_micro_price_and_obi


class NaiveFixedMM(BaseMarketMaker):
    """Tier 1 Baseline: Fixed symmetric quotes around mid price.

    Ignores inventory risk, volatility spikes, and adverse selection flow.
    """

    tier_key = "naive"
    display_name = "Naive MM"

    def __init__(
        self,
        account_id: int = BOT_ACCOUNT_ID,
        order_qty: int = 8,
        max_position: int = 150,
        half_spread_ticks: int = 1,
        quote_interval_ns: int = 100_000_000,
    ) -> None:
        super().__init__(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
            quote_interval_ns=quote_interval_ns,
        )
        self.half_spread_ticks = max(1, int(half_spread_ticks))

    def compute_quotes(
        self,
        view: dict,
        hud: dict,
        pos: int,
    ) -> Tuple[Optional[int], Optional[int], int, int, Dict[str, object]]:
        bids = view["bids"]
        asks = view["asks"]
        mid = int(round(0.5 * (int(bids[0][0]) + int(asks[0][0]))))
        micro, obi = compute_micro_price_and_obi(bids, asks, levels=3)

        bid_px = mid - self.half_spread_ticks
        ask_px = mid + self.half_spread_ticks
        return (
            bid_px,
            ask_px,
            self.order_qty,
            self.order_qty,
            {
                "micro_price": micro,
                "obi": obi,
                "skew_ticks": 0.0,
                "sigma": 0.0,
                "reservation_price": float(mid),
                "half_spread": float(self.half_spread_ticks),
                "defense": "NONE (FIXED)",
            },
        )