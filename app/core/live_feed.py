from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from PyQt6.QtCore import QThread, pyqtSignal

from app.bots.features import FeatureExtractor
from app.bots.registry import create_bot
from app.core.config import (
    BOT_ACCOUNT_ID,
    BOT_MAX_POSITION,
    CANDLE_BUCKET_NS,
    CRIMSON,
    EMERALD,
    GOLD_WARN,
    MAKER_FEE_BPS,
)
from app.core.demo_brokers import DemoBrokerAdapter
from app.core.live_research import LiveDataRecorder, ShadowPredictionTracker, get_fee_preset
from app.core.metrics import format_price

LOT_BTC = 0.001  # 1 lot = 1 mBTC (0.001 BTC)
NS_PER_MS = 1_000_000
LATENCY_BUCKET_EDGES_US = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0)
LIVE_MODEL_PATH = Path("models") / "obi_alpha_btc_live.onnx"
SYNTH_MODEL_PATH = Path("models") / "obi_alpha.onnx"

ENDPOINTS: Tuple[Tuple[str, str], ...] = (
    (
        "BINANCE-VISION",
        "wss://data-stream.binance.vision/stream?streams=btcusdt@depth20@100ms/btcusdt@trade",
    ),
    (
        "BINANCE-MAIN",
        "wss://stream.binance.com:9443/stream?streams=btcusdt@depth20@100ms/btcusdt@trade",
    ),
    ("BYBIT-SPOT", "wss://stream.bybit.com/v5/public/spot"),
)


def price_str_to_cents(val: str) -> int:
    return int(round(float(val) * 100.0))


def btc_qty_to_lots(val: str) -> int:
    q = float(val)
    if q <= 0.0:
        return 0
    return max(1, int(round(q / LOT_BTC)))


def parse_binance_combined(raw: dict) -> Tuple[Optional[dict], Optional[dict]]:
    stream = str(raw.get("stream") or "")
    data = raw.get("data")
    if not isinstance(data, dict):
        return None, None

    if "depth" in stream:
        bids = []
        asks = []
        for p_s, q_s in data.get("bids") or []:
            qty = btc_qty_to_lots(q_s)
            if qty > 0:
                bids.append((price_str_to_cents(p_s), qty, 1))
        for p_s, q_s in data.get("asks") or []:
            qty = btc_qty_to_lots(q_s)
            if qty > 0:
                asks.append((price_str_to_cents(p_s), qty, 1))
        bids.sort(key=lambda x: -x[0])
        asks.sort(key=lambda x: x[0])
        ts_ms = int(data.get("E") or int(time.time() * 1000))
        return {"ts_ns": ts_ms * NS_PER_MS, "bids": bids, "asks": asks}, None

    if "trade" in stream:
        ts_ms = int(data.get("T") or data.get("E") or int(time.time() * 1000))
        is_buyer_maker = bool(data.get("m", False))
        taker_side = "ask" if is_buyer_maker else "bid"
        return None, {
            "trade_id": int(data.get("t", 0)),
            "ts_ns": ts_ms * NS_PER_MS,
            "price": price_str_to_cents(str(data["p"])),
            "qty": btc_qty_to_lots(str(data["q"])),
            "taker_side": taker_side,
        }
    return None, None


class BybitBookState:
    def __init__(self, depth: int = 20) -> None:
        self.depth = depth
        self._bids: Dict[int, int] = {}
        self._asks: Dict[int, int] = {}

    def apply(self, msg_type: str, data: dict) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
        if msg_type == "snapshot":
            self._bids.clear()
            self._asks.clear()
        for p_s, q_s in data.get("b") or []:
            px = price_str_to_cents(p_s)
            qty = btc_qty_to_lots(q_s)
            if qty <= 0:
                self._bids.pop(px, None)
            else:
                self._bids[px] = qty
        for p_s, q_s in data.get("a") or []:
            px = price_str_to_cents(p_s)
            qty = btc_qty_to_lots(q_s)
            if qty <= 0:
                self._asks.pop(px, None)
            else:
                self._asks[px] = qty

        bids = [(px, self._bids[px], 1) for px in sorted(self._bids.keys(), reverse=True)[: self.depth]]
        asks = [(px, self._asks[px], 1) for px in sorted(self._asks.keys())[: self.depth]]
        return bids, asks


def parse_bybit_message(raw: dict, book: BybitBookState) -> Tuple[Optional[dict], List[dict]]:
    topic = str(raw.get("topic") or "")
    ts_ms = int(raw.get("ts") or int(time.time() * 1000))
    if topic.startswith("orderbook."):
        data = raw.get("data") or {}
        bids, asks = book.apply(str(raw.get("type") or "delta"), data)
        return {"ts_ns": ts_ms * NS_PER_MS, "bids": bids, "asks": asks}, []

    if topic.startswith("publicTrade."):
        trades: List[dict] = []
        for item in raw.get("data") or []:
            t_side = "bid" if str(item.get("S")) == "Buy" else "ask"
            raw_id = str(item.get("i") or "0")
            tid = int(raw_id) if raw_id.isdigit() else abs(hash(raw_id)) % (10**12)
            trades.append(
                {
                    "trade_id": tid,
                    "ts_ns": int(item.get("T") or ts_ms) * NS_PER_MS,
                    "price": price_str_to_cents(str(item["p"])),
                    "qty": btc_qty_to_lots(str(item["v"])),
                    "taker_side": t_side,
                }
            )
        return None, trades
    return None, []


class CandleBuilder:
    def __init__(self, max_candles: int = 72) -> None:
        self._candles: Deque[List[int]] = deque(maxlen=max_candles)

    def reset(self) -> None:
        self._candles.clear()

    def push_trade(self, ts_ns: int, price: int, qty: int) -> None:
        bucket = (ts_ns // CANDLE_BUCKET_NS) * CANDLE_BUCKET_NS
        if not self._candles or bucket > self._candles[-1][0]:
            self._candles.append([bucket, price, price, price, price, qty])
        elif bucket == self._candles[-1][0]:
            c = self._candles[-1]
            if price > c[2]:
                c[2] = price
            if price < c[3]:
                c[3] = price
            c[4] = price
            c[5] += qty

    def as_tuples(self) -> List[Tuple[int, int, int, int, int, int]]:
        return [(c[0], c[1], c[2], c[3], c[4], c[5]) for c in self._candles]


class LivePaperExchange:
    """Conservative fill-through paper exchange matching MarketSimulator's bot API."""

    def __init__(
        self,
        account_id: int = BOT_ACCOUNT_ID,
        max_position: int = BOT_MAX_POSITION,
        maker_fee_bps: float = MAKER_FEE_BPS,
    ) -> None:
        self.account_id = account_id
        self.max_position = max_position
        self.maker_fee_bps = float(maker_fee_bps)
        self.reset()

    def reset(self) -> None:
        self.now_ns: int = 0
        self.bids: List[Tuple[int, int, int]] = []
        self.asks: List[Tuple[int, int, int]] = []
        self.tape: Deque[dict] = deque(maxlen=80)
        self.candles = CandleBuilder(max_candles=72)
        self.trade_count: int = 0
        self._seq_id: int = 0
        self._next_oid: int = 1
        self._orders: Dict[int, dict] = {}
        self.position: int = 0
        self.cash_dollars: float = 0.0
        self.net_fees_dollars: float = 0.0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.equity_history: Deque[Tuple[int, float]] = deque(maxlen=220)
        self.trace: Deque[Tuple[int, str, str]] = deque(maxlen=40)
        self.risk_status: str = "PASS"
        self.halt_reason: str = ""
        self._lat_buckets: List[int] = [0] * 7
        self._lat_samples: Deque[float] = deque(maxlen=400)
        self._msg_times: Deque[float] = deque(maxlen=4000)
        self._last_eq_ns: int = 0

    def record_proc_latency_us(self, us: float) -> None:
        now_m = time.monotonic()
        self._lat_samples.append(us)
        self._msg_times.append(now_m)
        cutoff = now_m - 2.0
        while self._msg_times and self._msg_times[0] < cutoff:
            self._msg_times.popleft()
        idx = 6
        for i, edge in enumerate(LATENCY_BUCKET_EDGES_US):
            if us < edge:
                idx = i
                break
        self._lat_buckets[idx] += 1

    def mid_price(self) -> int:
        if self.bids and self.asks:
            return (self.bids[0][0] + self.asks[0][0]) // 2
        if self.bids:
            return self.bids[0][0]
        if self.asks:
            return self.asks[0][0]
        return 0

    def net_pnl_dollars(self) -> float:
        return self.cash_dollars + (self.position * LOT_BTC) * (self.mid_price() / 100.0)

    def apply_depth(self, ts_ns: int, bids: List[Tuple[int, int, int]], asks: List[Tuple[int, int, int]]) -> None:
        self.now_ns = max(self.now_ns, ts_ns)
        self.bids = bids
        self.asks = asks
        bid_map = {px: q for px, q, _ in bids}
        ask_map = {px: q for px, q, _ in asks}
        for o in self._orders.values():
            lvl_qty = bid_map.get(o["price"], 0) if o["side"] == "bid" else ask_map.get(o["price"], 0)
            o["ahead_qty"] = max(0, min(int(o["ahead_qty"]), int(lvl_qty)))
        if ts_ns - self._last_eq_ns >= 250_000_000 and self.mid_price() > 0:
            self.equity_history.append((ts_ns, self.net_pnl_dollars()))
            self._last_eq_ns = ts_ns

    def apply_trade(self, trade: dict) -> None:
        ts_ns = int(trade["ts_ns"])
        px = int(trade["price"])
        qty = int(trade["qty"])
        taker_side = str(trade["taker_side"])
        self.now_ns = max(self.now_ns, ts_ns)
        self.trade_count += 1
        self._seq_id += 1
        self.candles.push_trade(ts_ns, px, qty)

        is_bot_fill = False
        bot_role = ""
        filled_oids: List[int] = []
        for oid, o in list(self._orders.items()):
            side = o["side"]
            o_px = int(o["price"])
            rem = int(o["remaining_qty"])
            crossed = (side == "bid" and px < o_px) or (side == "ask" and px > o_px)
            if not crossed:
                continue
            fill_qty = min(rem, max(1, qty))
            notional = (fill_qty * LOT_BTC) * (o_px / 100.0)
            fee = notional * (self.maker_fee_bps / 10_000.0)
            if side == "bid":
                self.position += fill_qty
                self.cash_dollars -= notional + fee
                act = "BUY"
            else:
                self.position -= fill_qty
                self.cash_dollars += notional - fee
                act = "SELL"
            self.net_fees_dollars += fee
            self.maker_fills += 1
            o["remaining_qty"] = rem - fill_qty
            is_bot_fill = True
            bot_role = "MAKER"
            self.trace.append(
                (ts_ns, "FILL", f"{act} {fill_qty}m@{format_price(o_px)} f:{fee:.3f}")
            )
            if o["remaining_qty"] <= 0:
                filled_oids.append(oid)
        for oid in filled_oids:
            self._orders.pop(oid, None)

        self.tape.appendleft(
            {
                "seq_id": self._seq_id,
                "trade_id": int(trade.get("trade_id", self._seq_id)),
                "timestamp_ns": ts_ns,
                "price": px,
                "qty": qty,
                "taker_side": taker_side,
                "is_bot_fill": is_bot_fill,
                "bot_role": bot_role,
            }
        )

    def bot_market_view(self, account_id: int) -> dict:
        return {
            "timestamp_ns": self.now_ns,
            "mid_price": self.mid_price(),
            "bids": list(self.bids),
            "asks": list(self.asks),
        }

    def bot_cancel_order(self, account_id: int, order_id: int) -> None:
        self._orders.pop(int(order_id), None)

    def bot_submit_order(
        self,
        account_id: int,
        side: str,
        order_type: str,
        tif: str,
        price: int,
        qty: int,
        stp: str,
    ) -> dict:
        if self.risk_status == "HALT":
            return {"queued": False, "risk_reject": "HALT"}
        if not self.bids or not self.asks:
            return {"queued": False, "risk_reject": "NO_BOOK"}
        if side == "bid" and price >= self.asks[0][0]:
            return {"queued": False, "risk_reject": "POST_ONLY"}
        if side == "ask" and price <= self.bids[0][0]:
            return {"queued": False, "risk_reject": "POST_ONLY"}
        if abs(self.position + (qty if side == "bid" else -qty)) > self.max_position:
            return {"queued": False, "risk_reject": "POS_LIMIT"}

        lvl_map = {px: q for px, q, _ in (self.bids if side == "bid" else self.asks)}
        oid = self._next_oid
        self._next_oid += 1
        self._orders[oid] = {
            "order_id": oid,
            "side": side,
            "price": int(price),
            "remaining_qty": int(qty),
            "ahead_qty": int(lvl_map.get(int(price), 0)),
        }
        return {"queued": True, "deliver_ns": self.now_ns + 20_000_000, "order_id": oid}

    def trigger_kill_switch(self, reason: str = "MANUAL_KILL_SWITCH") -> int:
        n = len(self._orders)
        self._orders.clear()
        self.risk_status = "HALT"
        self.halt_reason = reason
        self.trace.append((self.now_ns, "HALT", f"{reason} (cleared {n})"))
        return n

    def reset_halt(self) -> None:
        self.risk_status = "PASS"
        self.halt_reason = ""
        self.trace.append((self.now_ns, "RISK", "Paper halt reset -> PASS"))

    def hud_snapshot(self, source_label: str, warning: str = "") -> dict:
        bb = self.bids[0][0] if self.bids else None
        ba = self.asks[0][0] if self.asks else None
        spread = (ba - bb) if (bb is not None and ba is not None) else None
        samples = sorted(self._lat_samples)
        if samples:
            p50 = samples[len(samples) // 2]
            p99 = samples[min(len(samples) - 1, int(len(samples) * 0.99))]
        else:
            p50 = 0.0
            p99 = 0.0
        now_m = time.monotonic()
        recent_msgs = sum(1 for t in self._msg_times if now_m - t <= 2.0)
        msg_per_sec = recent_msgs / 2.0

        return {
            "now_ns": self.now_ns,
            "mid_price": self.mid_price(),
            "best_bid": bb,
            "best_ask": ba,
            "spread": spread,
            "bids": self.bids[:12],
            "asks": self.asks[:12],
            "resting_orders": len(self.bids) + len(self.asks),
            "trade_count": self.trade_count,
            "tape": list(self.tape)[:48],
            "candles": self.candles.as_tuples(),
            "bot_open_orders": list(self._orders.values()),
            "bot_stats": {
                "position": self.position,
                "net_pnl_dollars": self.net_pnl_dollars(),
                "net_fees_dollars": self.net_fees_dollars,
                "total_fills": self.maker_fills + self.taker_fills,
                "maker_fills": self.maker_fills,
                "taker_fills": self.taker_fills,
                "equity_history": list(self.equity_history),
                "trace": list(self.trace),
                "risk_status": self.risk_status,
            },
            "risk": {"status": self.risk_status, "halt_reason": self.halt_reason},
            "latency": {
                "engine_ops_per_sec": msg_per_sec,
                "p50_us": p50,
                "p99_us": p99,
                "sample_count": sum(self._lat_buckets),
                "buckets": list(self._lat_buckets),
            },
            "invariants_ok": True,
            "active_chaos": [warning] if warning else [],
            "feed_mode": "live",
            "feed_source": source_label,
        }


class LiveFeedWorker(QThread):
    """Async public L2 WebSocket consumer + Part A recorder/scorecard + Part B demo broker hook."""

    snapshot_ready = pyqtSignal()
    status_message = pyqtSignal(str, str)
    replay_count_changed = pyqtSignal(int)

    def __init__(self, bot_tier: str = "onnx_ai", max_replay_frames: int = 600) -> None:
        super().__init__()
        self._bot_tier = bot_tier
        self._stop_event = threading.Event()
        self._cmd_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._lock = threading.Lock()
        self._running = True
        self._source_label = "CONNECTING"
        self._warning = ""
        self._latest_snapshot: Optional[dict] = None
        self._replay_buffer: Deque[dict] = deque(maxlen=max_replay_frames)
        self._last_emit = 0.0
        self._last_replay_ns = -1

        self._fee_preset_key = "spot_10"
        _, _, maker_bps, _ = get_fee_preset(self._fee_preset_key)
        self._ex = LivePaperExchange(
            account_id=BOT_ACCOUNT_ID, max_position=BOT_MAX_POSITION, maker_fee_bps=maker_bps
        )
        self._feat_ext = FeatureExtractor()
        self._recorder = LiveDataRecorder()
        self._scorecard = ShadowPredictionTracker(max_eval_window=2000, min_record_gap_ms=500)
        self._demo_broker: Optional[DemoBrokerAdapter] = None
        self._model_source = "synthetic_ood"
        self._bot = self._build_bot(self._bot_tier)

    def _build_bot(self, tier: str):
        if tier == "onnx_ai" and LIVE_MODEL_PATH.exists():
            self._model_source = "btc_live"
            return create_bot(tier, account_id=BOT_ACCOUNT_ID, order_qty=8, max_position=BOT_MAX_POSITION, model_path=LIVE_MODEL_PATH)
        self._model_source = "synthetic_ood"
        return create_bot(tier, account_id=BOT_ACCOUNT_ID, order_qty=8, max_position=BOT_MAX_POSITION, model_path=SYNTH_MODEL_PATH)

    def latest_snapshot(self) -> Optional[dict]:
        with self._lock:
            return self._latest_snapshot

    def replay_frame(self, index: int) -> Optional[dict]:
        with self._lock:
            if not self._replay_buffer:
                return None
            return self._replay_buffer[max(0, min(len(self._replay_buffer) - 1, index))]

    def replay_count(self) -> int:
        with self._lock:
            return len(self._replay_buffer)

    def is_recording(self) -> bool:
        return bool(self._recorder.active)

    def send_command(self, name: str, payload: Any = None) -> None:
        self._cmd_queue.put((name, payload))

    def stop(self) -> None:
        self._stop_event.set()
        self._recorder.stop()
        if self._demo_broker is not None:
            self._demo_broker.stop()
        self.wait(3000)

    def _drain_commands(self) -> None:
        changed = False
        while True:
            try:
                name, payload = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if name == "set_running":
                changed = True
                self._running = bool(payload)
            elif name == "toggle_running":
                changed = True
                self._running = not self._running
            elif name == "set_bot_tier":
                changed = True
                self._bot_tier = str(payload)
                self._bot = self._build_bot(self._bot_tier)
                self._scorecard.reset()
                self._ex.trigger_kill_switch("BOT_SWITCH")
                self._ex.reset_halt()
                self.status_message.emit(f"LIVE bot -> {self._bot_tier.upper()} ({self._model_source})", EMERALD)
            elif name == "reload_model":
                changed = True
                self._bot = self._build_bot(self._bot_tier)
                self._scorecard.reset()
                self.status_message.emit(f"Model reloaded -> {self._model_source.upper()}", EMERALD)
            elif name == "set_fee_preset":
                changed = True
                key, lbl, maker_bps, _ = get_fee_preset(str(payload))
                self._fee_preset_key = key
                self._ex.maker_fee_bps = maker_bps
                self.status_message.emit(f"Live paper fee preset -> {lbl}", EMERALD)
            elif name == "start_recording":
                changed = True
                p = self._recorder.start("btcusdt")
                self.status_message.emit(f"Recording live L2 -> {p.name}", EMERALD)
            elif name == "stop_recording":
                changed = True
                p = self._recorder.stop()
                self.status_message.emit(f"Stopped recording ({p.name if p else 'none'})", GOLD_WARN)
            elif name == "attach_demo_broker":
                changed = True
                if self._demo_broker is not None:
                    self._demo_broker.stop()
                broker = payload
                if isinstance(broker, DemoBrokerAdapter):
                    broker.set_book_provider(lambda: self._ex.bot_market_view(BOT_ACCOUNT_ID))
                    self._demo_broker = broker
                    self.status_message.emit(f"Attached demo broker: {broker.client.venue_key}", EMERALD)
            elif name == "detach_demo_broker":
                changed = True
                if self._demo_broker is not None:
                    self._demo_broker.stop()
                self._demo_broker = None
                self.status_message.emit("Demo broker detached -> PAPER mode", GOLD_WARN)
            elif name == "reset":
                changed = True
                self._ex.reset()
                self._bot.reset()
                self._feat_ext.reset()
                self._scorecard.reset()
                with self._lock:
                    self._replay_buffer.clear()
                    self._last_replay_ns = -1
                self.status_message.emit("Live paper session reset", EMERALD)
            elif name == "kill_switch":
                n = self._ex.trigger_kill_switch("MANUAL_KILL_SWITCH")
                if self._demo_broker is not None and self._demo_broker.connected:
                    self._demo_broker.cancel_all_async("HUD_KILL_SWITCH")
                self._emit_snapshot(force=True)
                self.status_message.emit(f"KILL SWITCH: cleared {n} paper + demo cancel-all", CRIMSON)
            elif name == "reset_halt":
                self._ex.reset_halt()
                self._emit_snapshot(force=True)
                self.status_message.emit("Paper Risk Gate reset -> PASS", EMERALD)
        if changed:
            self._emit_snapshot(force=True)

    def _emit_snapshot(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_emit) < 0.05:
            return
        self._last_emit = now
        snap = self._ex.hud_snapshot(self._source_label, warning=self._warning)
        telem = dict(self._bot.last_telemetry)
        demo_snap = self._demo_broker.snapshot() if self._demo_broker is not None else None
        demo_active = bool(demo_snap and demo_snap.get("enabled"))
        prefix = "BTC-LIVE" if self._model_source == "btc_live" else "OOD"
        telem["domain_note"] = f"{prefix} · {'DEMO' if demo_active else 'PAPER'}"
        snap["strategy"] = telem
        snap["bot_tier"] = self._bot_tier
        snap["sim_running"] = self._running
        snap["sim_speed"] = 1.0

        rec_st = self._recorder.status()
        rec_st["fee_preset"] = self._fee_preset_key
        rec_st["maker_fee_bps"] = self._ex.maker_fee_bps
        rec_st["model_source"] = self._model_source
        rec_st["scorecard"] = self._scorecard.summary(fee_bps=self._ex.maker_fee_bps)
        snap["research"] = rec_st
        snap["demo_exec"] = demo_snap

        with self._lock:
            self._latest_snapshot = snap
            if snap["now_ns"] != self._last_replay_ns and snap["now_ns"] > 0:
                self._replay_buffer.append(snap)
                self._last_replay_ns = int(snap["now_ns"])
                cnt = len(self._replay_buffer)
            else:
                cnt = -1
        if cnt >= 0:
            self.replay_count_changed.emit(cnt)
        self.snapshot_ready.emit()

    async def _stream_loop(self) -> None:
        import websockets

        ep_idx = 0
        while not self._stop_event.is_set():
            self._drain_commands()
            label, url = ENDPOINTS[ep_idx % len(ENDPOINTS)]
            self._source_label = label
            self._warning = f"CONNECTING {label}..."
            self.status_message.emit(f"Connecting to public L2 feed: {label} (BTCUSDT)...", GOLD_WARN)
            self._emit_snapshot(force=True)

            bybit_book = BybitBookState(depth=20)
            try:
                async with websockets.connect(url, open_timeout=6, ping_interval=15, ping_timeout=10) as ws:
                    if label == "BYBIT-SPOT":
                        sub = {"op": "subscribe", "args": ["orderbook.50.BTCUSDT", "publicTrade.BTCUSDT"]}
                        await ws.send(json.dumps(sub))
                    self._warning = ""
                    self.status_message.emit(
                        f"LIVE CONNECTED: {label} BTCUSDT (open LIVE LAB for Recorder / Demo API)", EMERALD
                    )

                    while not self._stop_event.is_set():
                        self._drain_commands()
                        try:
                            raw_txt = await asyncio.wait_for(ws.recv(), timeout=0.25)
                        except asyncio.TimeoutError:
                            continue

                        if not self._running:
                            continue

                        t0 = time.perf_counter_ns()
                        payload = json.loads(raw_txt)
                        depth_ev = None
                        trade_evs: List[dict] = []

                        if label.startswith("BINANCE"):
                            d, tr = parse_binance_combined(payload)
                            depth_ev = d
                            if tr is not None:
                                trade_evs.append(tr)
                        else:
                            d, trs = parse_bybit_message(payload, bybit_book)
                            depth_ev = d
                            trade_evs = trs

                        if depth_ev is not None:
                            self._ex.apply_depth(depth_ev["ts_ns"], depth_ev["bids"], depth_ev["asks"])
                        for tr in trade_evs:
                            self._ex.apply_trade(tr)

                        if depth_ev is not None or trade_evs:
                            hud_light = {
                                "now_ns": self._ex.now_ns,
                                "mid_price": self._ex.mid_price(),
                                "best_bid": self._ex.bids[0][0] if self._ex.bids else None,
                                "best_ask": self._ex.asks[0][0] if self._ex.asks else None,
                                "bids": self._ex.bids[:12],
                                "asks": self._ex.asks[:12],
                                "tape": list(self._ex.tape)[:32],
                                "bot_open_orders": list(self._ex._orders.values()),
                                "risk": {"status": self._ex.risk_status},
                            }
                            mid_now = float(hud_light["mid_price"] or 0.0)
                            self._scorecard.update_mid(hud_light["now_ns"], mid_now)

                            view = self._ex.bot_market_view(BOT_ACCOUNT_ID)
                            feats = self._feat_ext.extract(view, hud_light.get("tape"))
                            if feats is not None and view["bids"] and view["asks"] and self._recorder.active:
                                self._recorder.record_row(
                                    int(view["timestamp_ns"]),
                                    int(view["bids"][0][0]),
                                    int(view["asks"][0][0]),
                                    feats,
                                )

                            exec_target = self._ex
                            if self._demo_broker is not None and self._demo_broker.enabled:
                                exec_target = self._demo_broker
                                hud_light["bot_open_orders"] = self._demo_broker.bot_open_orders()

                            telem = self._bot.on_step(exec_target, hud_light)
                            if telem.get("alpha") is not None and mid_now > 0.0:
                                self._scorecard.record(int(hud_light["now_ns"]), mid_now, float(telem["alpha"]))

                            proc_us = (time.perf_counter_ns() - t0) / 1000.0
                            self._ex.record_proc_latency_us(proc_us)
                            self._emit_snapshot(force=False)
            except Exception as exc:
                self._warning = f"OFFLINE ({label}) — RETRYING"
                self.status_message.emit(f"Live feed {label} failed ({type(exc).__name__}), failing over...", CRIMSON)
                self._emit_snapshot(force=True)
                ep_idx += 1
                for _ in range(12):
                    if self._stop_event.is_set():
                        return
                    self._drain_commands()
                    await asyncio.sleep(0.15)

    def run(self) -> None:
        try:
            asyncio.run(self._stream_loop())
        except Exception as exc:
            self.status_message.emit(f"Live feed fatal error: {exc}", CRIMSON)