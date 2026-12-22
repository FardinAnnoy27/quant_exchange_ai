pub mod book;
pub mod engine;
pub mod ledger;
pub mod risk;
pub mod sim;
pub mod types;
pub mod wal;

pub fn core_ping() -> &'static str {
    "quant_engine online (rust core)"
}

#[cfg(feature = "python")]
mod py_bridge {
    use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyList};

    use crate::core_ping;
    use crate::engine::MatchingEngine;
    use crate::risk::RiskConfig;
    use crate::sim::{BotLatencyConfig, MarketSimulator};
    use crate::types::{
        CancelRequest, FeeSchedule, OrderRequest, OrderType, Side, StpPolicy, TimeInForce,
        CASH_SCALE,
    };

    const CASH_PER_DOLLAR: f64 = 100.0 * (CASH_SCALE as f64);

    fn cash_to_dollars(cash: i128) -> f64 {
        cash as f64 / CASH_PER_DOLLAR
    }

    fn dollars_f64_to_cash(dollars: f64) -> PyResult<i128> {
        if !dollars.is_finite() || dollars < 0.0 {
            return Err(PyValueError::new_err("dollar amount must be finite and >= 0"));
        }
        Ok((dollars * CASH_PER_DOLLAR).round() as i128)
    }

    fn side_str(side: Side) -> &'static str {
        match side {
            Side::Bid => "bid",
            Side::Ask => "ask",
        }
    }

    #[pyfunction]
    fn ping() -> &'static str {
        core_ping()
    }

    #[pyfunction]
    fn version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[pyfunction]
    fn cash_scale() -> i128 {
        CASH_SCALE
    }

    #[pyclass(name = "MatchingEngine")]
    pub struct PyEngine {
        inner: MatchingEngine,
    }

    #[pymethods]
    impl PyEngine {
        #[new]
        #[pyo3(signature = (maker_fee_bps=0, taker_fee_bps=0, wal_path=None))]
        fn new(maker_fee_bps: i64, taker_fee_bps: i64, wal_path: Option<String>) -> PyResult<Self> {
            let fees = FeeSchedule::new(maker_fee_bps, taker_fee_bps)
                .map_err(PyValueError::new_err)?;
            let inner = match wal_path {
                Some(p) => MatchingEngine::with_wal(fees, p)
                    .map_err(|e| PyIOError::new_err(e.to_string()))?,
                None => MatchingEngine::new(fees),
            };
            Ok(Self { inner })
        }

        fn create_account(
            &mut self,
            account_id: u32,
            initial_cash: i128,
            initial_shares: i64,
        ) -> PyResult<()> {
            self.inner
                .create_account(account_id, initial_cash, initial_shares)
                .map_err(PyValueError::new_err)
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (order_id, account_id, side, order_type, tif, price, qty, stp="cancel_newest", timestamp_ns=0))]
        fn submit_order(
            &mut self,
            py: Python<'_>,
            order_id: u64,
            account_id: u32,
            side: &str,
            order_type: &str,
            tif: &str,
            price: i64,
            qty: i64,
            stp: &str,
            timestamp_ns: u64,
        ) -> PyResult<Py<PyDict>> {
            let side = Side::parse_str(side)
                .ok_or_else(|| PyValueError::new_err(format!("invalid side: {side}")))?;
            let order_type = OrderType::parse_str(order_type).ok_or_else(|| {
                PyValueError::new_err(format!("invalid order_type: {order_type}"))
            })?;
            let tif = TimeInForce::parse_str(tif)
                .ok_or_else(|| PyValueError::new_err(format!("invalid tif: {tif}")))?;
            let stp = StpPolicy::parse_str(stp)
                .ok_or_else(|| PyValueError::new_err(format!("invalid stp: {stp}")))?;

            let report = self.inner.submit_order(OrderRequest {
                order_id,
                account_id,
                side,
                order_type,
                tif,
                price,
                qty,
                stp,
                timestamp_ns,
            });

            let out = PyDict::new(py);
            out.set_item("accepted", report.accepted)?;
            out.set_item("reject_reason", report.reject_reason.map(|r| r.as_str()))?;
            out.set_item("filled_qty", report.filled_qty)?;
            out.set_item("resting_qty", report.resting_qty)?;
            out.set_item("notional_filled", report.notional_filled)?;

            let fills = PyList::empty(py);
            for f in report.fills {
                let d = PyDict::new(py);
                d.set_item("seq_id", f.seq_id)?;
                d.set_item("trade_id", f.trade_id)?;
                d.set_item("price", f.price)?;
                d.set_item("qty", f.qty)?;
                d.set_item("maker_order_id", f.maker_order_id)?;
                d.set_item("taker_order_id", f.taker_order_id)?;
                d.set_item("maker_account_id", f.maker_account_id)?;
                d.set_item("taker_account_id", f.taker_account_id)?;
                d.set_item("taker_side", side_str(f.taker_side))?;
                d.set_item("maker_fee", f.maker_fee)?;
                d.set_item("taker_fee", f.taker_fee)?;
                d.set_item("timestamp_ns", f.timestamp_ns)?;
                fills.append(d)?;
            }
            out.set_item("fills", fills)?;
            Ok(out.unbind())
        }

        #[pyo3(signature = (order_id, account_id, timestamp_ns=0))]
        fn cancel_order(&mut self, order_id: u64, account_id: u32, timestamp_ns: u64) -> bool {
            self.inner
                .cancel_order(CancelRequest {
                    order_id,
                    account_id,
                    timestamp_ns,
                })
                .is_ok()
        }

        #[pyo3(signature = (depth=15))]
        fn snapshot(&self, py: Python<'_>, depth: usize) -> PyResult<Py<PyDict>> {
            let snap = self.inner.snapshot(depth);
            let out = PyDict::new(py);
            out.set_item("best_bid", snap.best_bid)?;
            out.set_item("best_ask", snap.best_ask)?;
            out.set_item("spread", snap.spread)?;
            let bids: Vec<(i64, i128, u32)> = snap
                .bids
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            let asks: Vec<(i64, i128, u32)> = snap
                .asks
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            out.set_item("bids", bids)?;
            out.set_item("asks", asks)?;
            Ok(out.unbind())
        }

        fn account_balance(&self, py: Python<'_>, account_id: u32) -> PyResult<Py<PyDict>> {
            let bal = self
                .inner
                .account_balance(account_id)
                .ok_or_else(|| PyValueError::new_err(format!("unknown account: {account_id}")))?;
            let out = PyDict::new(py);
            out.set_item("free_cash", bal.free_cash)?;
            out.set_item("reserved_cash", bal.reserved_cash)?;
            out.set_item("free_shares", bal.free_shares)?;
            out.set_item("reserved_shares", bal.reserved_shares)?;
            Ok(out.unbind())
        }

        fn queue_position(&self, order_id: u64) -> Option<(i64, u32)> {
            self.inner.queue_position(order_id)
        }

        fn verify_invariants(&self) -> PyResult<()> {
            self.inner
                .verify_invariants()
                .map_err(PyRuntimeError::new_err)
        }

        fn state_hash(&self) -> u64 {
            self.inner.state_hash()
        }

        fn exchange_fee_pool(&self) -> i128 {
            self.inner.exchange_fee_pool()
        }

        fn stats(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
            let out = PyDict::new(py);
            out.set_item("seq_id", self.inner.seq_id())?;
            out.set_item("trade_count", self.inner.trade_count())?;
            out.set_item("resting_orders", self.inner.resting_orders())?;
            out.set_item("exchange_fee_pool", self.inner.exchange_fee_pool())?;
            out.set_item("state_hash", self.inner.state_hash())?;
            Ok(out.unbind())
        }

        fn flush_wal(&mut self) -> PyResult<()> {
            self.inner
                .flush_wal()
                .map_err(|e| PyIOError::new_err(e.to_string()))
        }

        #[staticmethod]
        #[pyo3(signature = (wal_path, maker_fee_bps=0, taker_fee_bps=0))]
        fn replay_wal(wal_path: &str, maker_fee_bps: i64, taker_fee_bps: i64) -> PyResult<Self> {
            let fees = FeeSchedule::new(maker_fee_bps, taker_fee_bps)
                .map_err(PyValueError::new_err)?;
            let inner = MatchingEngine::replay_wal_file(wal_path, fees)
                .map_err(|e| PyIOError::new_err(e.to_string()))?;
            Ok(Self { inner })
        }
    }

    #[pyclass(name = "MarketSimulator")]
    pub struct PySimulator {
        inner: MarketSimulator,
    }

    #[pymethods]
    impl PySimulator {
        #[new]
        #[pyo3(signature = (seed=42, maker_fee_bps=-1, taker_fee_bps=3, initial_mid_ticks=10_000, wal_path=None))]
        fn new(
            seed: u64,
            maker_fee_bps: i64,
            taker_fee_bps: i64,
            initial_mid_ticks: i64,
            wal_path: Option<String>,
        ) -> PyResult<Self> {
            let fees = FeeSchedule::new(maker_fee_bps, taker_fee_bps)
                .map_err(PyValueError::new_err)?;
            let inner = match wal_path {
                Some(p) => MarketSimulator::with_wal(seed, fees, initial_mid_ticks, p)
                    .map_err(|e| PyIOError::new_err(e.to_string()))?,
                None => MarketSimulator::new(seed, fees, initial_mid_ticks)
                    .map_err(PyValueError::new_err)?,
            };
            Ok(Self { inner })
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
            account_id=100,
            initial_cash_dollars=100_000.0,
            initial_shares=500,
            submit_latency_ms=15,
            cancel_latency_ms=10,
            market_data_delay_ms=10,
            jitter_ms=0,
            max_order_qty=100,
            max_position_abs=150,
            max_price_collar_bps=500,
            max_orders_per_sec=40,
            max_drawdown_dollars=2_500.0,
            max_stale_feed_ms=3_000
        ))]
        fn register_bot(
            &mut self,
            account_id: u32,
            initial_cash_dollars: f64,
            initial_shares: i64,
            submit_latency_ms: u64,
            cancel_latency_ms: u64,
            market_data_delay_ms: u64,
            jitter_ms: u64,
            max_order_qty: i64,
            max_position_abs: i64,
            max_price_collar_bps: i64,
            max_orders_per_sec: u32,
            max_drawdown_dollars: f64,
            max_stale_feed_ms: u64,
        ) -> PyResult<()> {
            let cash = dollars_f64_to_cash(initial_cash_dollars)?;
            let max_dd = dollars_f64_to_cash(max_drawdown_dollars)?;
            let lat = BotLatencyConfig {
                submit_latency_ms,
                cancel_latency_ms,
                market_data_delay_ms,
                jitter_ms,
            };
            let risk = RiskConfig {
                max_order_qty,
                max_position_abs,
                warn_position_pct: 75,
                max_price_collar_bps,
                max_orders_per_sec,
                max_drawdown_cash: max_dd,
                warn_drawdown_pct: 60,
                max_stale_feed_ns: max_stale_feed_ms * 1_000_000,
            };
            self.inner
                .register_bot(account_id, cash, initial_shares, lat, risk)
                .map_err(PyValueError::new_err)
        }

        #[pyo3(signature = (account_id, submit_latency_ms, cancel_latency_ms, market_data_delay_ms, jitter_ms=0))]
        fn set_bot_latency(
            &mut self,
            account_id: u32,
            submit_latency_ms: u64,
            cancel_latency_ms: u64,
            market_data_delay_ms: u64,
            jitter_ms: u64,
        ) -> PyResult<()> {
            self.inner
                .set_bot_latency(
                    account_id,
                    BotLatencyConfig {
                        submit_latency_ms,
                        cancel_latency_ms,
                        market_data_delay_ms,
                        jitter_ms,
                    },
                )
                .map_err(PyValueError::new_err)
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (account_id, side, order_type, tif, price, qty, stp="cancel_newest"))]
        fn bot_submit_order(
            &mut self,
            py: Python<'_>,
            account_id: u32,
            side: &str,
            order_type: &str,
            tif: &str,
            price: i64,
            qty: i64,
            stp: &str,
        ) -> PyResult<Py<PyDict>> {
            let side = Side::parse_str(side)
                .ok_or_else(|| PyValueError::new_err(format!("invalid side: {side}")))?;
            let order_type = OrderType::parse_str(order_type).ok_or_else(|| {
                PyValueError::new_err(format!("invalid order_type: {order_type}"))
            })?;
            let tif = TimeInForce::parse_str(tif)
                .ok_or_else(|| PyValueError::new_err(format!("invalid tif: {tif}")))?;
            let stp = StpPolicy::parse_str(stp)
                .ok_or_else(|| PyValueError::new_err(format!("invalid stp: {stp}")))?;

            let rec = self
                .inner
                .bot_submit_order(account_id, side, order_type, tif, price, qty, stp)
                .map_err(PyValueError::new_err)?;
            let out = PyDict::new(py);
            out.set_item("queued", rec.queued)?;
            out.set_item("order_id", rec.order_id)?;
            out.set_item("deliver_ns", rec.deliver_ns)?;
            out.set_item("risk_reject", rec.risk_reject.map(|r| r.as_str()))?;
            out.set_item("risk_status", rec.risk_status.as_str())?;
            Ok(out.unbind())
        }

        fn bot_cancel_order(
            &mut self,
            py: Python<'_>,
            account_id: u32,
            order_id: u64,
        ) -> PyResult<Py<PyDict>> {
            let rec = self
                .inner
                .bot_cancel_order(account_id, order_id)
                .map_err(PyValueError::new_err)?;
            let out = PyDict::new(py);
            out.set_item("queued", rec.queued)?;
            out.set_item("deliver_ns", rec.deliver_ns)?;
            Ok(out.unbind())
        }

        fn bot_cancel_all(&mut self, account_id: u32) -> PyResult<usize> {
            self.inner
                .bot_cancel_all(account_id)
                .map_err(PyValueError::new_err)
        }

        #[pyo3(signature = (account_id, reason="MANUAL_KILL_SWITCH"))]
        fn trigger_kill_switch(&mut self, account_id: u32, reason: &str) -> PyResult<usize> {
            self.inner
                .trigger_kill_switch(account_id, reason)
                .map_err(PyValueError::new_err)
        }

        fn reset_risk_halt(&mut self, account_id: u32) -> PyResult<()> {
            self.inner
                .reset_risk_halt(account_id)
                .map_err(PyValueError::new_err)
        }

        #[pyo3(signature = (duration_ms=50))]
        fn step(&mut self, py: Python<'_>, duration_ms: u64) -> PyResult<Py<PyDict>> {
            let s = self.inner.step(duration_ms);
            let out = PyDict::new(py);
            out.set_item("now_ns", s.now_ns)?;
            out.set_item("mid_price", s.mid_price)?;
            out.set_item("fair_value_ticks", s.fair_value_ticks)?;
            out.set_item("best_bid", s.best_bid)?;
            out.set_item("best_ask", s.best_ask)?;
            out.set_item("spread", s.spread)?;
            out.set_item("trades_in_step", s.trades_in_step)?;
            out.set_item("active_chaos", s.active_chaos)?;
            let statuses: Vec<(u32, &str)> = s
                .risk_statuses
                .into_iter()
                .map(|(id, st)| (id, st.as_str()))
                .collect();
            out.set_item("risk_statuses", statuses)?;
            Ok(out.unbind())
        }

        #[pyo3(signature = (bot_id=100))]
        fn bot_market_view(&self, py: Python<'_>, bot_id: u32) -> PyResult<Py<PyDict>> {
            let v = self
                .inner
                .bot_market_view(bot_id)
                .map_err(PyValueError::new_err)?;
            let out = PyDict::new(py);
            out.set_item("timestamp_ns", v.timestamp_ns)?;
            out.set_item("best_bid", v.best_bid)?;
            out.set_item("best_ask", v.best_ask)?;
            out.set_item("spread", v.spread)?;
            out.set_item("mid_price", v.mid_price)?;
            out.set_item("last_trade_price", v.last_trade_price)?;
            let bids: Vec<(i64, i128, u32)> = v
                .bids
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            let asks: Vec<(i64, i128, u32)> = v
                .asks
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            out.set_item("bids", bids)?;
            out.set_item("asks", asks)?;
            Ok(out.unbind())
        }

        #[pyo3(signature = (bot_id=100, depth=15, tape_limit=40, candle_limit=80, history_limit=180))]
        fn hud_snapshot(
            &self,
            py: Python<'_>,
            bot_id: Option<u32>,
            depth: usize,
            tape_limit: usize,
            candle_limit: usize,
            history_limit: usize,
        ) -> PyResult<Py<PyDict>> {
            let s = self
                .inner
                .hud_snapshot(bot_id, depth, tape_limit, candle_limit, history_limit);
            let out = PyDict::new(py);
            out.set_item("now_ns", s.now_ns)?;
            out.set_item("mid_price", s.mid_price)?;
            out.set_item("fair_value_ticks", s.fair_value_ticks)?;
            out.set_item("last_trade_price", s.last_trade_price)?;
            out.set_item("best_bid", s.best_bid)?;
            out.set_item("best_ask", s.best_ask)?;
            out.set_item("spread", s.spread)?;
            out.set_item("seq_id", s.seq_id)?;
            out.set_item("trade_count", s.trade_count)?;
            out.set_item("resting_orders", s.resting_orders)?;
            out.set_item("exchange_fee_pool_dollars", cash_to_dollars(s.exchange_fee_pool))?;
            out.set_item("active_chaos", s.active_chaos)?;
            out.set_item("invariants_ok", s.invariants_ok)?;

            let bids: Vec<(i64, i128, u32)> = s
                .bids
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            let asks: Vec<(i64, i128, u32)> = s
                .asks
                .into_iter()
                .map(|l| (l.price, l.qty, l.order_count))
                .collect();
            out.set_item("bids", bids)?;
            out.set_item("asks", asks)?;

            let tape = PyList::empty(py);
            for t in s.tape {
                let d = PyDict::new(py);
                d.set_item("seq_id", t.seq_id)?;
                d.set_item("trade_id", t.trade_id)?;
                d.set_item("price", t.price)?;
                d.set_item("qty", t.qty)?;
                d.set_item("taker_side", side_str(t.taker_side))?;
                d.set_item("timestamp_ns", t.timestamp_ns)?;
                d.set_item("is_bot_fill", t.is_bot_fill)?;
                d.set_item("bot_role", t.bot_role)?;
                tape.append(d)?;
            }
            out.set_item("tape", tape)?;

            let candles = PyList::empty(py);
            for c in s.candles {
                candles.append((c.bucket_ns, c.open, c.high, c.low, c.close, c.volume))?;
            }
            out.set_item("candles", candles)?;

            let lat = PyDict::new(py);
            lat.set_item("sample_count", s.latency.sample_count)?;
            lat.set_item("p50_us", s.latency.p50_us)?;
            lat.set_item("p95_us", s.latency.p95_us)?;
            lat.set_item("p99_us", s.latency.p99_us)?;
            lat.set_item("max_us", s.latency.max_us)?;
            lat.set_item("buckets", s.latency.buckets.to_vec())?;
            lat.set_item("total_ops", s.latency.total_ops)?;
            lat.set_item("engine_ops_per_sec", s.latency.engine_ops_per_sec)?;
            out.set_item("latency", lat)?;

            if let Some(bs) = s.bot_stats {
                let d = PyDict::new(py);
                d.set_item("account_id", bs.account_id)?;
                d.set_item("net_pnl_dollars", cash_to_dollars(bs.net_pnl_cash))?;
                d.set_item("current_equity_dollars", cash_to_dollars(bs.current_equity_cash))?;
                d.set_item("position", bs.position)?;
                d.set_item("free_cash_dollars", cash_to_dollars(bs.free_cash))?;
                d.set_item("reserved_cash_dollars", cash_to_dollars(bs.reserved_cash))?;
                d.set_item("free_shares", bs.free_shares)?;
                d.set_item("reserved_shares", bs.reserved_shares)?;
                d.set_item("maker_fills", bs.maker_fills)?;
                d.set_item("taker_fills", bs.taker_fills)?;
                d.set_item("total_fills", bs.total_fills)?;
                d.set_item("total_volume", bs.total_volume)?;
                d.set_item("net_fees_dollars", cash_to_dollars(bs.net_fees_cash))?;
                d.set_item("orders_submitted", bs.orders_submitted)?;
                d.set_item("orders_rejected_risk", bs.orders_rejected_risk)?;
                d.set_item("orders_rejected_engine", bs.orders_rejected_engine)?;
                d.set_item("orders_dropped_halt", bs.orders_dropped_halt)?;
                d.set_item("resting_orders", bs.resting_orders)?;
                d.set_item("risk_status", bs.risk_status.as_str())?;
                let eq: Vec<(u64, f64, i64, u64)> = bs
                    .equity_history
                    .into_iter()
                    .map(|p| (p.timestamp_ns, p.net_pnl_dollars, p.position, p.total_fills))
                    .collect();
                d.set_item("equity_history", eq)?;
                let tr: Vec<(u64, String, String)> = bs
                    .trace
                    .into_iter()
                    .map(|e| (e.timestamp_ns, e.tag, e.message))
                    .collect();
                d.set_item("trace", tr)?;
                out.set_item("bot_stats", d)?;
            } else {
                out.set_item("bot_stats", py.None())?;
            }

            let open_orders = PyList::empty(py);
            for o in s.bot_open_orders {
                let d = PyDict::new(py);
                d.set_item("order_id", o.order_id)?;
                d.set_item("side", side_str(o.side))?;
                d.set_item("price", o.price)?;
                d.set_item("initial_qty", o.initial_qty)?;
                d.set_item("remaining_qty", o.remaining_qty)?;
                d.set_item("ahead_qty", o.ahead_qty)?;
                d.set_item("ahead_orders", o.ahead_orders)?;
                d.set_item("timestamp_ns", o.timestamp_ns)?;
                open_orders.append(d)?;
            }
            out.set_item("bot_open_orders", open_orders)?;

            if let Some(rk) = s.risk {
                let d = PyDict::new(py);
                d.set_item("status", rk.status.as_str())?;
                d.set_item("halt_reason", rk.halt_reason)?;
                d.set_item("reasons", rk.reasons)?;
                d.set_item("peak_equity_dollars", cash_to_dollars(rk.peak_equity_cash))?;
                d.set_item("drawdown_dollars", cash_to_dollars(rk.drawdown_cash))?;
                d.set_item("orders_last_sec", rk.orders_last_sec)?;
                let evs: Vec<(u64, &str, String, String)> = rk
                    .events
                    .into_iter()
                    .map(|e| (e.timestamp_ns, e.status.as_str(), e.code, e.detail))
                    .collect();
                d.set_item("events", evs)?;
                out.set_item("risk", d)?;
            } else {
                out.set_item("risk", py.None())?;
            }

            Ok(out.unbind())
        }

        #[pyo3(signature = (drop_ticks=80, sweep_qty=450))]
        fn inject_flash_crash(&mut self, drop_ticks: i64, sweep_qty: i64) {
            self.inner.inject_flash_crash(drop_ticks, sweep_qty);
        }

        #[pyo3(signature = (side="ask", qty=400))]
        fn inject_whale_sweep(&mut self, side: &str, qty: i64) -> PyResult<()> {
            let side = Side::parse_str(side)
                .ok_or_else(|| PyValueError::new_err(format!("invalid side: {side}")))?;
            self.inner.inject_whale_sweep(side, qty);
            Ok(())
        }

        #[pyo3(signature = (side="bid", duration_ms=1500, intensity=3))]
        fn inject_toxic_flow(&mut self, side: &str, duration_ms: u64, intensity: u32) -> PyResult<()> {
            let side = Side::parse_str(side)
                .ok_or_else(|| PyValueError::new_err(format!("invalid side: {side}")))?;
            self.inner.inject_toxic_flow(side, duration_ms, intensity);
            Ok(())
        }

        #[pyo3(signature = (extra_ms=120, duration_ms=2000))]
        fn inject_latency_spike(&mut self, extra_ms: u64, duration_ms: u64) {
            self.inner.inject_latency_spike(extra_ms, duration_ms);
        }

        #[pyo3(signature = (extra_spread_ticks=10, duration_ms=2000))]
        fn inject_spread_shock(&mut self, extra_spread_ticks: i64, duration_ms: u64) {
            self.inner.inject_spread_shock(extra_spread_ticks, duration_ms);
        }

        fn verify_invariants(&self) -> PyResult<()> {
            self.inner
                .verify_invariants()
                .map_err(PyRuntimeError::new_err)
        }

        fn state_hash(&self) -> u64 {
            self.inner.state_hash()
        }

        fn flush_wal(&mut self) -> PyResult<()> {
            self.inner
                .flush_wal()
                .map_err(|e| PyIOError::new_err(e.to_string()))
        }

        fn trade_count(&self) -> u64 {
            self.inner.trade_count()
        }
    }

    #[pymodule]
    fn quant_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(ping, m)?)?;
        m.add_function(wrap_pyfunction!(version, m)?)?;
        m.add_function(wrap_pyfunction!(cash_scale, m)?)?;
        m.add_class::<PyEngine>()?;
        m.add_class::<PySimulator>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ping_returns_expected_string() {
        assert!(core_ping().contains("rust core"));
    }
}