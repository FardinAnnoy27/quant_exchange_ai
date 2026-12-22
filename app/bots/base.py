from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Set, Tuple

from app.core.config import BOT_ACCOUNT_ID
from app.core.metrics import format_price


class BaseMarketMaker(ABC):
    """Shared Post-Only quote lifecycle, dedup, position cap, and clean trace formatting."""

    tier_key: str = "base"
    display_name: str = "Base MM"

    def __init__(
        self,
        account_id: int = BOT_ACCOUNT_ID,
        order_qty: int = 8,
        max_position: int = 150,
        quote_interval_ns: int = 100_000_000,
    ) -> None:
        self.account_id = account_id
        self.order_qty = order_qty
        self.max_position = max_position
        self.quote_interval_ns = quote_interval_ns
        self._last_action_ns: int = -quote_interval_ns
        self._pending_submit_until: Dict[str, int] = {"bid": 0, "ask": 0}
        self._pending_cancels: Set[int] = set()
        self.last_telemetry: Dict[str, object] = self._empty_telemetry("WARMUP")

    def _empty_telemetry(self, note: str) -> Dict[str, object]:
        return {
            "tier": self.tier_key,
            "model_name": self.display_name,
            "micro_price": None,
            "obi": 0.0,
            "skew_ticks": 0.0,
            "sigma": 0.0,
            "reservation_price": None,
            "half_spread": 0.0,
            "alpha": None,
            "probs": None,
            "infer_us": None,
            "defense": "",
            "target_bid": None,
            "target_ask": None,
            "note": note,
        }

    def reset(self) -> None:
        self._last_action_ns = -self.quote_interval_ns
        self._pending_submit_until = {"bid": 0, "ask": 0}
        self._pending_cancels.clear()
        self.last_telemetry = self._empty_telemetry("WARMUP")

    @abstractmethod
    def compute_quotes(
        self,
        view: dict,
        hud: dict,
        pos: int,
    ) -> Tuple[Optional[int], Optional[int], int, int, Dict[str, object]]:
        """Returns (target_bid, target_ask, bid_qty, ask_qty, telemetry_updates).

        Returning None for a side pulls/suppresses resting quotes on that side.
        """

    def on_step(self, sim: object, hud: dict) -> Dict[str, object]:
        now_ns = int(hud["now_ns"])
        if now_ns - self._last_action_ns < self.quote_interval_ns:
            return self.last_telemetry
        self._last_action_ns = now_ns

        risk = hud.get("risk") or {}
        if risk.get("status") == "HALT":
            self._pending_cancels.clear()
            self.last_telemetry = self._empty_telemetry(
                f"HALT ({risk.get('halt_reason') or 'STOPPED'})"
            )
            return self.last_telemetry

        view = sim.bot_market_view(self.account_id)
        bids = view.get("bids") or []
        asks = view.get("asks") or []
        if not bids or not asks:
            self.last_telemetry = self._empty_telemetry("NO BOOK")
            return self.last_telemetry

        best_bid = int(bids[0][0])
        best_ask = int(asks[0][0])
        if best_ask <= best_bid:
            self.last_telemetry = self._empty_telemetry("ZERO SPREAD")
            return self.last_telemetry

        bs = hud.get("bot_stats") or {}
        pos = int(bs.get("position", 0))

        target_bid, target_ask, bid_qty, ask_qty, extra = self.compute_quotes(view, hud, pos)

        # Enforce strict PostOnly bounds so quotes never cross on arrival relative to current view
        if target_bid is not None:
            target_bid = min(int(target_bid), best_ask - 1)
        if target_ask is not None:
            target_ask = max(int(target_ask), best_bid + 1)
        if target_bid is not None and target_ask is not None and target_bid >= target_ask:
            target_bid = min(target_bid, best_ask - 1)
            target_ask = max(target_ask, target_bid + 1)

        open_orders = hud.get("bot_open_orders") or []
        live_ids = {int(o["order_id"]) for o in open_orders}
        self._pending_cancels.intersection_update(live_ids)

        side_orders: Dict[str, Optional[dict]] = {"bid": None, "ask": None}
        for o in open_orders:
            s = str(o["side"])
            if side_orders[s] is None:
                side_orders[s] = o
            else:
                oid = int(o["order_id"])
                if oid not in self._pending_cancels:
                    sim.bot_cancel_order(self.account_id, oid)
                    self._pending_cancels.add(oid)

        notes = []
        plan = (
            ("bid", target_bid, max(1, int(bid_qty))),
            ("ask", target_ask, max(1, int(ask_qty))),
        )
        for side, tgt_px, qty in plan:
            existing = side_orders[side]
            tag = "B" if side == "bid" else "A"

            if tgt_px is None:
                if existing is not None:
                    oid = int(existing["order_id"])
                    if oid not in self._pending_cancels:
                        sim.bot_cancel_order(self.account_id, oid)
                        self._pending_cancels.add(oid)
                    notes.append(f"PULL {tag}")
                else:
                    notes.append(f"HOLD {tag}-OFF")
                continue

            if existing is not None:
                cur_px = int(existing["price"])
                oid = int(existing["order_id"])
                if abs(cur_px - tgt_px) >= 1 and oid not in self._pending_cancels:
                    sim.bot_cancel_order(self.account_id, oid)
                    self._pending_cancels.add(oid)
                    notes.append(f"CXL {tag}@{format_price(cur_px)}")
                continue

            if now_ns < self._pending_submit_until[side]:
                continue

            if side == "bid" and pos + qty > self.max_position:
                notes.append("POS CAP B")
                continue
            if side == "ask" and pos - qty < -self.max_position:
                notes.append("POS CAP A")
                continue

            rec = sim.bot_submit_order(
                self.account_id,
                side,
                "limit",
                "post_only",
                tgt_px,
                qty,
                "cancel_newest",
            )
            if rec.get("queued"):
                deliver = int(rec.get("deliver_ns") or (now_ns + 50_000_000))
                self._pending_submit_until[side] = deliver + 10_000_000
                notes.append(f"Q {tag}@{format_price(tgt_px)}")
            else:
                notes.append(str(rec.get("risk_reject") or "REJ"))

        telem = self._empty_telemetry(" | ".join(notes) if notes else "HOLDING")
        telem.update(extra)
        telem["target_bid"] = target_bid
        telem["target_ask"] = target_ask
        self.last_telemetry = telem
        return telem