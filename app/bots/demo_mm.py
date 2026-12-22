from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

from app.core.config import BOT_ACCOUNT_ID
from app.core.metrics import compute_micro_price_and_obi


class DemoMarketMaker:
    """Lightweight passive Post-Only quoter for Phase 3 live HUD telemetry.

    Phase 4 adds the full 3-tier comparison suite (Naive MM, Avellaneda-Stoikov, ONNX AI).
    """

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
        self.last_telemetry: Dict[str, object] = {
            "micro_price": None,
            "obi": 0.0,
            "skew_ticks": 0.0,
            "target_bid": None,
            "target_ask": None,
            "note": "WARMUP",
        }

    def reset(self) -> None:
        self._last_action_ns = -self.quote_interval_ns
        self._pending_submit_until = {"bid": 0, "ask": 0}
        self._pending_cancels.clear()
        self.last_telemetry = {
            "micro_price": None,
            "obi": 0.0,
            "skew_ticks": 0.0,
            "target_bid": None,
            "target_ask": None,
            "note": "WARMUP",
        }

    def on_step(self, sim: object, hud: dict) -> Dict[str, object]:
        now_ns = int(hud["now_ns"])
        if now_ns - self._last_action_ns < self.quote_interval_ns:
            return self.last_telemetry
        self._last_action_ns = now_ns

        risk = hud.get("risk") or {}
        if risk.get("status") == "HALT":
            self._pending_cancels.clear()
            self.last_telemetry = {
                "micro_price": None,
                "obi": 0.0,
                "skew_ticks": 0.0,
                "target_bid": None,
                "target_ask": None,
                "note": f"HALT ({risk.get('halt_reason') or 'STOPPED'})",
            }
            return self.last_telemetry

        view = sim.bot_market_view(self.account_id)
        bids = view.get("bids") or []
        asks = view.get("asks") or []
        if not bids or not asks:
            self.last_telemetry["note"] = "NO BOOK"
            return self.last_telemetry

        best_bid = int(bids[0][0])
        best_ask = int(asks[0][0])
        spread = best_ask - best_bid
        if spread <= 0:
            self.last_telemetry["note"] = "ZERO SPREAD"
            return self.last_telemetry

        micro, obi = compute_micro_price_and_obi(bids, asks, levels=3)
        bs = hud.get("bot_stats") or {}
        pos = int(bs.get("position", 0))

        # Soft inventory skew + light OBI lean
        inv_ratio = max(-1.0, min(1.0, pos / float(max(1, self.max_position))))
        skew_ticks = (-2.2 * inv_ratio) + (0.8 * obi)
        center = (micro if micro is not None else view["mid_price"]) + skew_ticks

        # Stay passive on PostOnly side of the touch
        raw_bid = int(round(center - max(1.0, spread * 0.45)))
        raw_ask = int(round(center + max(1.0, spread * 0.45)))
        target_bid = min(raw_bid, best_ask - 1)
        target_ask = max(raw_ask, best_bid + 1)

        # Widen slightly if inventory is heavy
        if abs(inv_ratio) > 0.70:
            if pos > 0:
                target_bid = min(target_bid, best_bid - 2)
            else:
                target_ask = max(target_ask, best_ask + 2)

        open_orders = hud.get("bot_open_orders") or []
        live_ids = {int(o["order_id"]) for o in open_orders}
        self._pending_cancels.intersection_update(live_ids)

        side_orders: Dict[str, Optional[dict]] = {"bid": None, "ask": None}
        for o in open_orders:
            s = o["side"]
            if side_orders[s] is None:
                side_orders[s] = o
            else:
                oid = int(o["order_id"])
                if oid not in self._pending_cancels:
                    sim.bot_cancel_order(self.account_id, oid)
                    self._pending_cancels.add(oid)

        targets: Tuple[Tuple[str, int], ...] = (("bid", target_bid), ("ask", target_ask))
        notes = []
        for side, tgt_px in targets:
            existing = side_orders[side]
            if existing is not None:
                cur_px = int(existing["price"])
                oid = int(existing["order_id"])
                if abs(cur_px - tgt_px) >= 1 and oid not in self._pending_cancels:
                    sim.bot_cancel_order(self.account_id, oid)
                    self._pending_cancels.add(oid)
                    notes.append(f"CXL {side[0].upper()}@{cur_px}")
                continue

            if now_ns < self._pending_submit_until[side]:
                continue

            # Guard against pushing beyond max position
            if side == "bid" and pos + self.order_qty > self.max_position:
                notes.append("POS CAP BID")
                continue
            if side == "ask" and pos - self.order_qty < -self.max_position:
                notes.append("POS CAP ASK")
                continue

            rec = sim.bot_submit_order(
                self.account_id,
                side,
                "limit",
                "post_only",
                tgt_px,
                self.order_qty,
                "cancel_newest",
            )
            if rec.get("queued"):
                deliver = int(rec.get("deliver_ns") or (now_ns + 50_000_000))
                self._pending_submit_until[side] = deliver + 10_000_000
                notes.append(f"Q {side[0].upper()}@{tgt_px}")
            else:
                notes.append(str(rec.get("risk_reject") or "REJ"))

        self.last_telemetry = {
            "micro_price": micro,
            "obi": obi,
            "skew_ticks": skew_ticks,
            "target_bid": target_bid,
            "target_ask": target_ask,
            "note": " | ".join(notes) if notes else "HOLDING",
        }
        return self.last_telemetry