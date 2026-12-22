from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from decimal import Decimal, ROUND_DOWN
from typing import Callable, Deque, Dict, List, Optional, Tuple

ALLOWED_DEMO_HOSTS = frozenset({"demo-api.binance.com", "api-demo.bybit.com"})

DEMO_VENUES: Tuple[Tuple[str, str], ...] = (
    ("binance_demo", "BINANCE SPOT DEMO (demo-api.binance.com)"),
    ("bybit_demo", "BYBIT V5 DEMO (api-demo.bybit.com)"),
)


def _assert_demo_url(base_url: str) -> None:
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    if host not in ALLOWED_DEMO_HOSTS:
        raise ValueError(f"Refusing non-demo host '{host}'. Allowed: {sorted(ALLOWED_DEMO_HOSTS)}")


def _floor_to_step(value: Decimal, step: Decimal) -> str:
    if step <= 0:
        return format(value, "f")
    units = (value / step).to_integral_value(rounding=ROUND_DOWN)
    quant = units * step
    txt = format(quant.normalize(), "f")
    return txt if txt != "-0" else "0"


def format_qty_step(qty_btc: float, step_size: str) -> str:
    return _floor_to_step(Decimal(str(qty_btc)), Decimal(step_size))


def format_price_tick(price_cents: int, tick_size: str) -> str:
    val = Decimal(int(price_cents)) / Decimal(100)
    return _floor_to_step(val, Decimal(tick_size))


class _BaseDemoClient:
    venue_key: str = "base"
    base_url: str = ""

    def __init__(self, api_key: str, api_secret: str, symbol: str = "BTCUSDT", timeout_s: float = 6.0) -> None:
        _assert_demo_url(self.base_url)
        self.api_key = api_key.strip()
        self.api_secret = api_secret.strip()
        self.symbol = symbol.upper()
        self.timeout_s = float(timeout_s)
        self._time_offset_ms: int = 0
        self.tick_size: str = "0.01"
        self.step_size: str = "0.00001"
        self.min_qty: float = 0.00001
        self.last_rtt_ms: float = 0.0

    def _http_json(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> dict:
        req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {err_body[:240]}") from exc
        finally:
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
        return json.loads(raw) if raw else {}

    def sync(self) -> None:
        raise NotImplementedError

    def fetch_account(self) -> List[Dict[str, str]]:
        raise NotImplementedError

    def fetch_open_orders(self) -> List[Dict[str, object]]:
        raise NotImplementedError

    def fetch_recent_trades(self) -> List[Dict[str, str]]:
        raise NotImplementedError

    def place_post_only_limit(self, side: str, price_cents: int, qty_btc: float) -> dict:
        raise NotImplementedError

    def cancel_order(self, order_id: str) -> dict:
        raise NotImplementedError

    def cancel_all(self) -> dict:
        raise NotImplementedError


class BinanceSpotDemoClient(_BaseDemoClient):
    """Binance Spot Demo Mode REST client (zero listenKey — post-Feb 2026 compliant)."""

    venue_key = "binance_demo"
    base_url = "https://demo-api.binance.com"

    def _sign_query(self, params: Dict[str, object]) -> str:
        ts_ms = int(time.time() * 1000) + self._time_offset_ms
        all_params = dict(params)
        all_params["timestamp"] = ts_ms
        all_params["recvWindow"] = 5000
        qs = urllib.parse.urlencode(all_params)
        sig = hmac.new(self.api_secret.encode("utf-8"), qs.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{qs}&signature={sig}"

    def _signed_request(self, method: str, path: str, params: Optional[Dict[str, object]] = None) -> dict:
        if not self.api_key or not self.api_secret:
            raise ValueError("Missing Binance Demo API key/secret")
        qs = self._sign_query(params or {})
        url = f"{self.base_url}{path}?{qs}"
        headers = {"X-MBX-APIKEY": self.api_key}
        return self._http_json(method, url, headers=headers)

    def sync(self) -> None:
        t_data = self._http_json("GET", f"{self.base_url}/api/v3/time")
        srv_ms = int(t_data.get("serverTime", int(time.time() * 1000)))
        self._time_offset_ms = srv_ms - int(time.time() * 1000)

        info = self._http_json("GET", f"{self.base_url}/api/v3/exchangeInfo?symbol={self.symbol}")
        for sym in info.get("symbols") or []:
            if str(sym.get("symbol")) != self.symbol:
                continue
            for flt in sym.get("filters") or []:
                ft = str(flt.get("filterType"))
                if ft == "PRICE_FILTER" and flt.get("tickSize"):
                    self.tick_size = str(flt["tickSize"])
                elif ft == "LOT_SIZE":
                    if flt.get("stepSize"):
                        self.step_size = str(flt["stepSize"])
                    if flt.get("minQty"):
                        self.min_qty = float(flt["minQty"])

    def fetch_account(self) -> List[Dict[str, str]]:
        data = self._signed_request("GET", "/api/v3/account")
        rows: List[Dict[str, str]] = []
        for b in data.get("balances") or []:
            free = float(b.get("free", 0.0))
            locked = float(b.get("locked", 0.0))
            if free > 0.0 or locked > 0.0 or b.get("asset") in ("USDT", "BTC", "USDC", "BNB"):
                rows.append({"asset": str(b["asset"]), "free": f"{free:.6f}", "locked": f"{locked:.6f}"})
        return rows[:10]

    def fetch_open_orders(self) -> List[Dict[str, object]]:
        data = self._signed_request("GET", "/api/v3/openOrders", {"symbol": self.symbol})
        orders: List[Dict[str, object]] = []
        for o in (data if isinstance(data, list) else []):
            orig = float(o.get("origQty", 0.0))
            exec_q = float(o.get("executedQty", 0.0))
            orders.append(
                {
                    "order_id": str(o.get("orderId", "")),
                    "side": "bid" if str(o.get("side")) == "BUY" else "ask",
                    "price": int(round(float(o.get("price", 0.0)) * 100.0)),
                    "price_str": str(o.get("price", "0")),
                    "qty_str": str(o.get("origQty", "0")),
                    "remaining_qty": max(0, int(round((orig - exec_q) * 1000.0))),
                    "status": str(o.get("status", "NEW")),
                }
            )
        return orders

    def fetch_recent_trades(self) -> List[Dict[str, str]]:
        data = self._signed_request("GET", "/api/v3/myTrades", {"symbol": self.symbol, "limit": 20})
        out: List[Dict[str, str]] = []
        for tr in reversed(data if isinstance(data, list) else []):
            out.append(
                {
                    "id": str(tr.get("id", "")),
                    "side": "BUY" if tr.get("isBuyer") else "SELL",
                    "price": str(tr.get("price", "")),
                    "qty": str(tr.get("qty", "")),
                    "fee": f"{tr.get('commission', '0')} {tr.get('commissionAsset', '')}",
                }
            )
        return out

    def place_post_only_limit(self, side: str, price_cents: int, qty_btc: float) -> dict:
        # LIMIT_MAKER enforces strict Post-Only without timeInForce
        params = {
            "symbol": self.symbol,
            "side": "BUY" if side == "bid" else "SELL",
            "type": "LIMIT_MAKER",
            "quantity": format_qty_step(qty_btc, self.step_size),
            "price": format_price_tick(price_cents, self.tick_size),
        }
        return self._signed_request("POST", "/api/v3/order", params)

    def cancel_order(self, order_id: str) -> dict:
        return self._signed_request("DELETE", "/api/v3/order", {"symbol": self.symbol, "orderId": str(order_id)})

    def cancel_all(self) -> dict:
        return self._signed_request("DELETE", "/api/v3/openOrders", {"symbol": self.symbol})


class BybitV5DemoClient(_BaseDemoClient):
    """Bybit V5 Demo Trading REST client (REST-only, WS Trade not supported on Demo)."""

    venue_key = "bybit_demo"
    base_url = "https://api-demo.bybit.com"
    step_size = "0.00001"
    tick_size = "0.01"

    def _build_headers(self, payload: str) -> Dict[str, str]:
        ts_ms = str(int(time.time() * 1000) + self._time_offset_ms)
        recv_win = "5000"
        pre_sign = f"{ts_ms}{self.api_key}{recv_win}{payload}"
        sig = hmac.new(self.api_secret.encode("utf-8"), pre_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        return {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-TIMESTAMP": ts_ms,
            "X-BAPI-RECV-WINDOW": recv_win,
            "X-BAPI-SIGN": sig,
            "X-BAPI-SIGN-TYPE": "2",
            "Content-Type": "application/json",
        }

    def _signed_request(self, method: str, path: str, params: Optional[Dict[str, object]] = None) -> dict:
        if not self.api_key or not self.api_secret:
            raise ValueError("Missing Bybit Demo API key/secret")
        p = params or {}
        if method == "GET":
            qs = urllib.parse.urlencode(p)
            url = f"{self.base_url}{path}?{qs}" if qs else f"{self.base_url}{path}"
            res = self._http_json("GET", url, headers=self._build_headers(qs))
        else:
            raw_body = json.dumps(p, separators=(",", ":"))
            url = f"{self.base_url}{path}"
            res = self._http_json(method, url, headers=self._build_headers(raw_body), body=raw_body.encode("utf-8"))
        if int(res.get("retCode", 0)) != 0:
            raise RuntimeError(f"Bybit err {res.get('retCode')}: {res.get('retMsg')}")
        return res

    def sync(self) -> None:
        t_data = self._http_json("GET", f"{self.base_url}/v5/market/time")
        srv_raw = t_data.get("time")
        if srv_raw:
            srv_ms = int(srv_raw)
            if srv_ms < 10_000_000_000:
                srv_ms *= 1000
            self._time_offset_ms = srv_ms - int(time.time() * 1000)

    def fetch_account(self) -> List[Dict[str, str]]:
        res = self._signed_request("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"})
        rows: List[Dict[str, str]] = []
        acct_list = (res.get("result") or {}).get("list") or []
        if acct_list:
            for c in acct_list[0].get("coin") or []:
                bal = float(c.get("walletBalance") or 0.0)
                locked = float(c.get("locked") or 0.0)
                if bal > 0.0 or locked > 0.0 or c.get("coin") in ("USDT", "BTC", "USDC", "ETH"):
                    rows.append({"asset": str(c.get("coin")), "free": f"{bal - locked:.6f}", "locked": f"{locked:.6f}"})
        return rows[:10]

    def fetch_open_orders(self) -> List[Dict[str, object]]:
        res = self._signed_request("GET", "/v5/order/realtime", {"category": "spot", "symbol": self.symbol})
        orders: List[Dict[str, object]] = []
        for o in (res.get("result") or {}).get("list") or []:
            leaves = float(o.get("leavesQty") or 0.0)
            orders.append(
                {
                    "order_id": str(o.get("orderId", "")),
                    "side": "bid" if str(o.get("side")) == "Buy" else "ask",
                    "price": int(round(float(o.get("price") or 0.0) * 100.0)),
                    "price_str": str(o.get("price", "0")),
                    "qty_str": str(o.get("qty", "0")),
                    "remaining_qty": max(0, int(round(leaves * 1000.0))),
                    "status": str(o.get("orderStatus", "New")),
                }
            )
        return orders

    def fetch_recent_trades(self) -> List[Dict[str, str]]:
        res = self._signed_request(
            "GET", "/v5/execution/list", {"category": "spot", "symbol": self.symbol, "limit": 20}
        )
        out: List[Dict[str, str]] = []
        for tr in (res.get("result") or {}).get("list") or []:
            out.append(
                {
                    "id": str(tr.get("execId", "")),
                    "side": str(tr.get("side", "")).upper(),
                    "price": str(tr.get("execPrice", "")),
                    "qty": str(tr.get("execQty", "")),
                    "fee": f"{tr.get('execFee', '0')} {tr.get('feeCurrency', '')}",
                }
            )
        return out

    def place_post_only_limit(self, side: str, price_cents: int, qty_btc: float) -> dict:
        payload = {
            "category": "spot",
            "symbol": self.symbol,
            "side": "Buy" if side == "bid" else "Sell",
            "orderType": "Limit",
            "qty": format_qty_step(qty_btc, self.step_size),
            "price": format_price_tick(price_cents, self.tick_size),
            "timeInForce": "PostOnly",
        }
        return self._signed_request("POST", "/v5/order/create", payload)

    def cancel_order(self, order_id: str) -> dict:
        return self._signed_request(
            "POST", "/v5/order/cancel", {"category": "spot", "symbol": self.symbol, "orderId": str(order_id)}
        )

    def cancel_all(self) -> dict:
        return self._signed_request("POST", "/v5/order/cancel-all", {"category": "spot", "symbol": self.symbol})


def create_demo_client(venue: str, api_key: str, api_secret: str) -> _BaseDemoClient:
    v = venue.lower().strip()
    if v == "binance_demo":
        return BinanceSpotDemoClient(api_key, api_secret)
    if v == "bybit_demo":
        return BybitV5DemoClient(api_key, api_secret)
    raise ValueError(f"Unknown demo venue: {venue}")


def load_env_demo_keys(venue: str) -> Tuple[str, str]:
    if venue == "binance_demo":
        return os.environ.get("BINANCE_DEMO_API_KEY", ""), os.environ.get("BINANCE_DEMO_API_SECRET", "")
    if venue == "bybit_demo":
        return os.environ.get("BYBIT_DEMO_API_KEY", ""), os.environ.get("BYBIT_DEMO_API_SECRET", "")
    return "", ""


class DemoBrokerAdapter:
    """Async REST execution wrapper so demo HTTP calls never block WebSocket or UI."""

    def __init__(
        self,
        client: _BaseDemoClient,
        order_qty_btc: float = 0.001,
        max_notional_usd: float = 250.0,
        max_open_orders: int = 2,
        min_order_interval_s: float = 0.6,
        poll_interval_s: float = 1.5,
    ) -> None:
        self.client = client
        self.order_qty_btc = max(0.0001, float(order_qty_btc))
        self.max_notional_usd = max(10.0, float(max_notional_usd))
        self.max_open_orders = int(max_open_orders)
        self.min_order_interval_s = float(min_order_interval_s)
        self.poll_interval_s = float(poll_interval_s)

        self._lock = threading.Lock()
        self._cmd_q: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._book_provider: Optional[Callable[[], dict]] = None
        self._last_submit_mono: float = 0.0

        self.connected = False
        self.enabled = False
        self.status_msg = "Disconnected"
        self.last_error = ""
        self._balances: List[Dict[str, str]] = []
        self._open_orders: List[Dict[str, object]] = []
        self._recent_trades: List[Dict[str, str]] = []
        self._logs: Deque[str] = deque(maxlen=24)

    def set_book_provider(self, fn: Callable[[], dict]) -> None:
        self._book_provider = fn

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_loop, name="DemoBrokerThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.enabled = False
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)

    def request_connect(self) -> None:
        self.start()
        self._cmd_q.put(("connect", None))

    def set_enabled(self, flag: bool) -> None:
        with self._lock:
            self.enabled = bool(flag and self.connected)
            self.status_msg = "DEMO EXEC ACTIVE" if self.enabled else ("Connected (idle)" if self.connected else "Disconnected")
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] {self.status_msg}")

    def cancel_all_async(self, reason: str = "MANUAL") -> None:
        self.set_enabled(False)
        self._cmd_q.put(("cancel_all", reason))

    # --- Duck-typed bot interface matching MarketSimulator / LivePaperExchange ---
    def bot_market_view(self, account_id: int) -> dict:
        if self._book_provider is not None:
            return self._book_provider()
        return {"timestamp_ns": 0, "mid_price": 0, "bids": [], "asks": []}

    def bot_open_orders(self) -> List[Dict[str, object]]:
        with self._lock:
            return list(self._open_orders)

    def bot_cancel_order(self, account_id: int, order_id: int | str) -> None:
        if not self.connected:
            return
        self._cmd_q.put(("cancel", str(order_id)))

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
        # Note: intentionally uses configured safe order_qty_btc instead of sim lot count
        if not (self.connected and self.enabled):
            return {"queued": False, "risk_reject": "DEMO_OFF"}
        notional = self.order_qty_btc * (float(price) / 100.0)
        if notional > self.max_notional_usd:
            return {"queued": False, "risk_reject": f"NOTIONAL>{self.max_notional_usd:.0f}"}
        with self._lock:
            if len(self._open_orders) >= self.max_open_orders:
                return {"queued": False, "risk_reject": "MAX_OPEN"}
        now_m = time.monotonic()
        if now_m - self._last_submit_mono < self.min_order_interval_s:
            return {"queued": False, "risk_reject": "RATE_LIMIT"}
        self._last_submit_mono = now_m
        self._cmd_q.put(("submit", (side, int(price), self.order_qty_btc)))
        return {"queued": True, "deliver_ns": time.time_ns() + 250_000_000}

    def _poll_once(self) -> None:
        bal = self.client.fetch_account()
        orders = self.client.fetch_open_orders()
        trades = self.client.fetch_recent_trades()
        with self._lock:
            self._balances = bal
            self._open_orders = orders
            self._recent_trades = trades
            self.last_error = ""

    def _log(self, msg: str) -> None:
        with self._lock:
            self._logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _run_loop(self) -> None:
        last_poll = 0.0
        while not self._stop_ev.is_set():
            try:
                cmd, payload = self._cmd_q.get(timeout=0.15)
            except queue.Empty:
                cmd, payload = "", None

            try:
                if cmd == "connect":
                    self.client.sync()
                    self._poll_once()
                    with self._lock:
                        self.connected = True
                        self.status_msg = f"Connected ({self.client.venue_key})"
                        self.last_error = ""
                    self._log(f"Connected {self.client.venue_key} tick={self.client.tick_size} step={self.client.step_size}")
                elif cmd == "submit" and self.connected:
                    side, px, q_btc = payload  # type: ignore[misc]
                    self.client.place_post_only_limit(side, px, q_btc)
                    self._log(f"PLACED {side.upper()} {q_btc} BTC @ ${px / 100.0:,.2f}")
                    self._poll_once()
                elif cmd == "cancel" and self.connected:
                    self.client.cancel_order(str(payload))
                    self._log(f"CANCEL {payload}")
                elif cmd == "cancel_all" and self.connected:
                    self.client.cancel_all()
                    self._log(f"CANCEL ALL ({payload})")
                    self._poll_once()
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
                    if cmd == "connect":
                        self.connected = False
                        self.status_msg = "Connect failed"
                self._log(f"ERR: {str(exc)[:90]}")

            if self.connected and (time.monotonic() - last_poll) >= self.poll_interval_s:
                last_poll = time.monotonic()
                try:
                    self._poll_once()
                except Exception as exc:
                    with self._lock:
                        self.last_error = str(exc)
                    self._log(f"POLL ERR: {str(exc)[:80]}")

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "venue": self.client.venue_key,
                "base_url": self.client.base_url,
                "connected": self.connected,
                "enabled": self.enabled,
                "status_msg": self.status_msg,
                "last_error": self.last_error,
                "rtt_ms": round(self.client.last_rtt_ms, 1),
                "order_qty_btc": self.order_qty_btc,
                "max_notional_usd": self.max_notional_usd,
                "balances": list(self._balances),
                "open_orders": list(self._open_orders),
                "recent_trades": list(self._recent_trades),
                "logs": list(self._logs),
            }