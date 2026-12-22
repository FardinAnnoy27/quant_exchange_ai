use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::io;
use std::path::Path;
use std::time::Instant;

use crate::engine::MatchingEngine;
use crate::risk::{RiskConfig, RiskGate, RiskRejectReason, RiskSnapshot, RiskStatus};
use crate::types::{
    dollars_to_cash, AccountId, CancelRequest, FeeSchedule, Fill, OrderId, OrderRequest,
    OrderType, PriceLevelSnapshot, PriceTick, Qty, Side, StpPolicy, TimeInForce, CASH_SCALE,
};

const LP_ACCOUNTS: &[AccountId] = &[1, 2, 3, 4, 5, 6];
const NOISE_ACCOUNTS: &[AccountId] = &[7, 8, 9, 10, 11, 12];
const INFORMED_ACCOUNTS: &[AccountId] = &[13, 14, 15, 16];
const WHALE_ACCOUNT: AccountId = 17;

const NS_PER_MS: u64 = 1_000_000;
const LP_LEVELS_PER_AGENT: usize = 2; // 6 * 2 = 12 levels/side
const LP_REFRESH_NS: u64 = 50 * NS_PER_MS;
const NOISE_INTERVAL_NS: u64 = 20 * NS_PER_MS;
const INFORMED_INTERVAL_NS: u64 = 40 * NS_PER_MS;
const CANDLE_BUCKET_NS: u64 = 1_000 * NS_PER_MS; // 1 s simulated candles
const MD_SAMPLE_INTERVAL_NS: u64 = 10 * NS_PER_MS;

#[derive(Clone, Debug)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn range_u64(&mut self, max: u64) -> u64 {
        if max <= 1 {
            0
        } else {
            self.next_u64() % max
        }
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Approximate standard normal in [-3, 3] via Irwin-Hall (fast, deterministic).
    #[inline]
    fn approx_normal(&mut self) -> f64 {
        let mut sum = 0.0;
        for _ in 0..6 {
            sum += self.next_f64();
        }
        (sum - 3.0) * std::f64::consts::SQRT_2
    }
}

#[derive(Clone, Debug)]
pub struct BotLatencyConfig {
    pub submit_latency_ms: u64,
    pub cancel_latency_ms: u64,
    pub market_data_delay_ms: u64,
    pub jitter_ms: u64,
}

impl Default for BotLatencyConfig {
    fn default() -> Self {
        Self {
            submit_latency_ms: 15,
            cancel_latency_ms: 10,
            market_data_delay_ms: 10,
            jitter_ms: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BotSubmitReceipt {
    pub queued: bool,
    pub order_id: Option<OrderId>,
    pub deliver_ns: Option<u64>,
    pub risk_reject: Option<RiskRejectReason>,
    pub risk_status: RiskStatus,
}

#[derive(Clone, Debug)]
pub struct BotCancelReceipt {
    pub queued: bool,
    pub deliver_ns: u64,
}

#[derive(Clone, Debug)]
pub struct BotOpenOrder {
    pub order_id: OrderId,
    pub side: Side,
    pub price: PriceTick,
    pub initial_qty: Qty,
    pub remaining_qty: Qty,
    pub ahead_qty: Qty,
    pub ahead_orders: u32,
    pub timestamp_ns: u64,
}

#[derive(Clone, Debug)]
pub struct EquityPoint {
    pub timestamp_ns: u64,
    pub net_pnl_dollars: f64,
    pub position: Qty,
    pub total_fills: u64,
}

#[derive(Clone, Debug)]
pub struct BotTraceEntry {
    pub timestamp_ns: u64,
    pub tag: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct BotStats {
    pub account_id: AccountId,
    pub initial_equity_cash: i128,
    pub current_equity_cash: i128,
    pub net_pnl_cash: i128,
    pub realized_cash_delta: i128,
    pub position: Qty,
    pub free_cash: i128,
    pub reserved_cash: i128,
    pub free_shares: Qty,
    pub reserved_shares: Qty,
    pub maker_fills: u64,
    pub taker_fills: u64,
    pub total_fills: u64,
    pub total_volume: u64,
    pub net_fees_cash: i128,
    pub orders_submitted: u64,
    pub orders_rejected_risk: u64,
    pub orders_rejected_engine: u64,
    pub orders_dropped_halt: u64,
    pub resting_orders: usize,
    pub risk_status: RiskStatus,
    pub equity_history: Vec<EquityPoint>,
    pub trace: Vec<BotTraceEntry>,
}

struct BotState {
    account_id: AccountId,
    initial_shares: Qty,
    initial_cash: i128,
    initial_equity_cash: i128,
    latency: BotLatencyConfig,
    risk: RiskGate,
    maker_fills: u64,
    taker_fills: u64,
    total_volume: u64,
    net_fees_cash: i128,
    orders_submitted: u64,
    orders_rejected_risk: u64,
    orders_rejected_engine: u64,
    orders_dropped_halt: u64,
    equity_history: VecDeque<EquityPoint>,
    trace: VecDeque<BotTraceEntry>,
    last_history_ns: u64,
}

impl BotState {
    fn push_trace(&mut self, ts: u64, tag: &str, msg: String) {
        if self.trace.len() >= 48 {
            self.trace.pop_front();
        }
        self.trace.push_back(BotTraceEntry {
            timestamp_ns: ts,
            tag: tag.to_string(),
            message: msg,
        });
    }
}

#[derive(Clone, Debug)]
pub struct TradeTapeEntry {
    pub seq_id: u64,
    pub trade_id: u64,
    pub price: PriceTick,
    pub qty: Qty,
    pub maker_account_id: AccountId,
    pub taker_account_id: AccountId,
    pub taker_side: Side,
    pub maker_fee: i128,
    pub taker_fee: i128,
    pub timestamp_ns: u64,
    pub is_bot_fill: bool,
    pub bot_role: Option<String>,
}

#[derive(Copy, Clone, Debug)]
pub struct Candle {
    pub bucket_ns: u64,
    pub open: PriceTick,
    pub high: PriceTick,
    pub low: PriceTick,
    pub close: PriceTick,
    pub volume: u64,
}

#[derive(Clone, Debug)]
pub struct DelayedMarketView {
    pub timestamp_ns: u64,
    pub best_bid: Option<PriceTick>,
    pub best_ask: Option<PriceTick>,
    pub spread: Option<PriceTick>,
    pub mid_price: PriceTick,
    pub last_trade_price: PriceTick,
    pub bids: Vec<PriceLevelSnapshot>,
    pub asks: Vec<PriceLevelSnapshot>,
}

#[derive(Clone, Debug)]
pub struct LatencySummary {
    pub sample_count: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub max_us: f64,
    /// Buckets: [<0.5, 0.5-1, 1-2, 2-5, 5-10, 10-25, >=25] us
    pub buckets: [u32; 7],
    pub total_ops: u64,
    pub engine_ops_per_sec: f64,
}

#[derive(Clone, Debug)]
pub struct StepSummary {
    pub now_ns: u64,
    pub mid_price: PriceTick,
    pub fair_value_ticks: f64,
    pub best_bid: Option<PriceTick>,
    pub best_ask: Option<PriceTick>,
    pub spread: Option<PriceTick>,
    pub trades_in_step: u64,
    pub active_chaos: Vec<String>,
    pub risk_statuses: Vec<(AccountId, RiskStatus)>,
}

#[derive(Clone, Debug)]
pub struct HudSnapshot {
    pub now_ns: u64,
    pub mid_price: PriceTick,
    pub fair_value_ticks: f64,
    pub last_trade_price: PriceTick,
    pub best_bid: Option<PriceTick>,
    pub best_ask: Option<PriceTick>,
    pub spread: Option<PriceTick>,
    pub bids: Vec<PriceLevelSnapshot>,
    pub asks: Vec<PriceLevelSnapshot>,
    pub tape: Vec<TradeTapeEntry>,
    pub candles: Vec<Candle>,
    pub latency: LatencySummary,
    pub seq_id: u64,
    pub trade_count: u64,
    pub resting_orders: usize,
    pub exchange_fee_pool: i128,
    pub active_chaos: Vec<String>,
    pub bot_stats: Option<BotStats>,
    pub bot_open_orders: Vec<BotOpenOrder>,
    pub risk: Option<RiskSnapshot>,
    pub invariants_ok: bool,
}

#[derive(Clone, Debug)]
enum ScheduledKind {
    BotSubmit {
        order_id: OrderId,
        account_id: AccountId,
        side: Side,
        order_type: OrderType,
        tif: TimeInForce,
        price: PriceTick,
        qty: Qty,
        stp: StpPolicy,
    },
    BotCancel {
        account_id: AccountId,
        order_id: OrderId,
    },
    ChaosSweep {
        side: Side,
        qty: Qty,
    },
    LpRefresh,
    NoiseTick,
    InformedTick,
}

struct ScheduledItem {
    deliver_ns: u64,
    tie_seq: u64,
    kind: ScheduledKind,
}

impl Eq for ScheduledItem {}
impl PartialEq for ScheduledItem {
    fn eq(&self, other: &Self) -> bool {
        self.deliver_ns == other.deliver_ns && self.tie_seq == other.tie_seq
    }
}
impl Ord for ScheduledItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.deliver_ns
            .cmp(&other.deliver_ns)
            .then_with(|| self.tie_seq.cmp(&other.tie_seq))
    }
}
impl PartialOrd for ScheduledItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
struct ToxicFlowState {
    side: Side,
    end_ns: u64,
    intensity: u32,
}

pub struct MarketSimulator {
    engine: MatchingEngine,
    fees: FeeSchedule,
    market_rng: XorShift64,
    latency_rng: XorShift64,
    now_ns: u64,
    next_order_id: OrderId,
    next_tie_seq: u64,
    anchor_ticks: f64,
    fair_value_ticks: f64,
    drift_ticks: f64,
    last_mark_price: PriceTick,
    last_trade_price: PriceTick,
    external_feed_ns: Option<u64>,
    queue: BinaryHeap<Reverse<ScheduledItem>>,
    lp_orders: BTreeMap<(AccountId, Side, usize), (OrderId, PriceTick)>,
    bots: BTreeMap<AccountId, BotState>,
    bot_ids: HashMap<AccountId, ()>,
    tape: VecDeque<TradeTapeEntry>,
    candles: VecDeque<Candle>,
    current_candle: Option<Candle>,
    md_history: VecDeque<DelayedMarketView>,
    last_md_sample_ns: u64,
    // Chaos states
    toxic_flow: Option<ToxicFlowState>,
    latency_spike_extra_ms: u64,
    latency_spike_end_ns: u64,
    spread_shock_extra_ticks: i64,
    spread_shock_end_ns: u64,
    // Telemetry
    match_latencies_ns: VecDeque<u64>,
    total_engine_ops: u64,
    total_engine_time_ns: u128,
}

impl MarketSimulator {
    pub fn new(
        seed: u64,
        fees: FeeSchedule,
        initial_mid_ticks: PriceTick,
    ) -> Result<Self, String> {
        let engine = MatchingEngine::new(fees);
        Self::build(engine, seed, fees, initial_mid_ticks)
    }

    pub fn with_wal<P: AsRef<Path>>(
        seed: u64,
        fees: FeeSchedule,
        initial_mid_ticks: PriceTick,
        wal_path: P,
    ) -> io::Result<Self> {
        let engine = MatchingEngine::with_wal(fees, wal_path)?;
        Self::build(engine, seed, fees, initial_mid_ticks)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    }

    fn build(
        mut engine: MatchingEngine,
        seed: u64,
        fees: FeeSchedule,
        initial_mid_ticks: PriceTick,
    ) -> Result<Self, String> {
        if initial_mid_ticks < 200 {
            return Err("initial_mid_ticks must be >= 200".to_string());
        }
        let huge_cash = dollars_to_cash(50_000_000).ok_or_else(|| "cash overflow".to_string())?;
        for &a in LP_ACCOUNTS
            .iter()
            .chain(NOISE_ACCOUNTS.iter())
            .chain(INFORMED_ACCOUNTS.iter())
            .chain(std::iter::once(&WHALE_ACCOUNT))
        {
            engine.create_account(a, huge_cash, 1_000_000)?;
        }

        let mut sim = Self {
            engine,
            fees,
            market_rng: XorShift64::new(seed),
            latency_rng: XorShift64::new(seed ^ 0xA5A5_5A5A_1234_9876),
            now_ns: 0,
            next_order_id: 1,
            next_tie_seq: 1,
            anchor_ticks: initial_mid_ticks as f64,
            fair_value_ticks: initial_mid_ticks as f64,
            drift_ticks: 0.0,
            last_mark_price: initial_mid_ticks,
            last_trade_price: initial_mid_ticks,
            external_feed_ns: None,
            queue: BinaryHeap::new(),
            lp_orders: BTreeMap::new(),
            bots: BTreeMap::new(),
            bot_ids: HashMap::new(),
            tape: VecDeque::new(),
            candles: VecDeque::new(),
            current_candle: None,
            md_history: VecDeque::new(),
            last_md_sample_ns: 0,
            toxic_flow: None,
            latency_spike_extra_ms: 0,
            latency_spike_end_ns: 0,
            spread_shock_extra_ticks: 0,
            spread_shock_end_ns: 0,
            match_latencies_ns: VecDeque::new(),
            total_engine_ops: 0,
            total_engine_time_ns: 0,
        };

        sim.refresh_lps(false);
        sim.record_md_sample();
        sim.schedule(LP_REFRESH_NS, ScheduledKind::LpRefresh);
        sim.schedule(NOISE_INTERVAL_NS, ScheduledKind::NoiseTick);
        sim.schedule(INFORMED_INTERVAL_NS, ScheduledKind::InformedTick);
        Ok(sim)
    }

    #[inline]
    fn alloc_order_id(&mut self) -> OrderId {
        let id = self.next_order_id;
        self.next_order_id += 1;
        id
    }

    #[inline]
    fn schedule(&mut self, deliver_ns: u64, kind: ScheduledKind) {
        let tie_seq = self.next_tie_seq;
        self.next_tie_seq += 1;
        self.queue.push(Reverse(ScheduledItem {
            deliver_ns,
            tie_seq,
            kind,
        }));
    }

    #[inline]
    fn record_engine_latency(&mut self, elapsed_ns: u64) {
        self.total_engine_ops += 1;
        self.total_engine_time_ns += elapsed_ns as u128;
        if self.match_latencies_ns.len() >= 2048 {
            self.match_latencies_ns.pop_front();
        }
        self.match_latencies_ns.push_back(elapsed_ns);
    }

    fn exec_submit(&mut self, req: OrderRequest) -> crate::types::OrderReport {
        let t0 = Instant::now();
        let report = self.engine.submit_order(req);
        self.record_engine_latency(t0.elapsed().as_nanos() as u64);

        if !report.fills.is_empty() {
            for fill in &report.fills {
                self.on_fill(fill);
            }
        }
        report
    }

    fn exec_cancel(&mut self, req: CancelRequest) -> bool {
        let t0 = Instant::now();
        let ok = self.engine.cancel_order(req).is_ok();
        self.record_engine_latency(t0.elapsed().as_nanos() as u64);
        ok
    }

    fn on_fill(&mut self, fill: &Fill) {
        self.last_trade_price = fill.price;
        self.update_candle(fill.timestamp_ns, fill.price, fill.qty as u64);

        let maker_is_bot = self.bot_ids.contains_key(&fill.maker_account_id);
        let taker_is_bot = self.bot_ids.contains_key(&fill.taker_account_id);
        let is_bot_fill = maker_is_bot || taker_is_bot;
        let bot_role = if maker_is_bot && taker_is_bot {
            Some("MAKER+TAKER".to_string())
        } else if maker_is_bot {
            Some("MAKER".to_string())
        } else if taker_is_bot {
            Some("TAKER".to_string())
        } else {
            None
        };

        if maker_is_bot {
            if let Some(bot) = self.bots.get_mut(&fill.maker_account_id) {
                bot.maker_fills += 1;
                bot.total_volume += fill.qty as u64;
                bot.net_fees_cash += fill.maker_fee;
                let side_lbl = match fill.taker_side {
                    Side::Bid => "SELL",
                    Side::Ask => "BUY",
                };
                let fee_dollars = fill.maker_fee as f64 / (100.0 * CASH_SCALE as f64);
                bot.push_trace(
                    fill.timestamp_ns,
                    "FILL",
                    format!(
                        "MAKER {side_lbl} {} @ {:.2} (fee {:+.3})",
                        fill.qty,
                        fill.price as f64 / 100.0,
                        fee_dollars
                    ),
                );
            }
        }
        if taker_is_bot {
            if let Some(bot) = self.bots.get_mut(&fill.taker_account_id) {
                bot.taker_fills += 1;
                bot.total_volume += fill.qty as u64;
                bot.net_fees_cash += fill.taker_fee;
                let side_lbl = match fill.taker_side {
                    Side::Bid => "BUY",
                    Side::Ask => "SELL",
                };
                let fee_dollars = fill.taker_fee as f64 / (100.0 * CASH_SCALE as f64);
                bot.push_trace(
                    fill.timestamp_ns,
                    "FILL",
                    format!(
                        "TAKER {side_lbl} {} @ {:.2} (fee {:+.3})",
                        fill.qty,
                        fill.price as f64 / 100.0,
                        fee_dollars
                    ),
                );
            }
        }

        if self.tape.len() >= 200 {
            self.tape.pop_front();
        }
        self.tape.push_back(TradeTapeEntry {
            seq_id: fill.seq_id,
            trade_id: fill.trade_id,
            price: fill.price,
            qty: fill.qty,
            maker_account_id: fill.maker_account_id,
            taker_account_id: fill.taker_account_id,
            taker_side: fill.taker_side,
            maker_fee: fill.maker_fee,
            taker_fee: fill.taker_fee,
            timestamp_ns: fill.timestamp_ns,
            is_bot_fill,
            bot_role,
        });
    }

    fn update_candle(&mut self, ts_ns: u64, price: PriceTick, qty: u64) {
        let bucket = (ts_ns / CANDLE_BUCKET_NS) * CANDLE_BUCKET_NS;
        match &mut self.current_candle {
            Some(c) if c.bucket_ns == bucket => {
                c.high = c.high.max(price);
                c.low = c.low.min(price);
                c.close = price;
                c.volume += qty;
            }
            Some(c) => {
                let finished = *c;
                if self.candles.len() >= 120 {
                    self.candles.pop_front();
                }
                self.candles.push_back(finished);
                self.current_candle = Some(Candle {
                    bucket_ns: bucket,
                    open: price,
                    high: price,
                    low: price,
                    close: price,
                    volume: qty,
                });
            }
            None => {
                self.current_candle = Some(Candle {
                    bucket_ns: bucket,
                    open: price,
                    high: price,
                    low: price,
                    close: price,
                    volume: qty,
                });
            }
        }
    }

    #[inline]
    fn current_mid_or_mark(&self) -> PriceTick {
        let snap = self.engine.snapshot(1);
        match (snap.best_bid, snap.best_ask) {
            (Some(b), Some(a)) => (b + a) / 2,
            _ => self.last_mark_price,
        }
    }

    #[inline]
    fn bot_position_and_equity(&self, bot_id: AccountId, ref_price: PriceTick) -> (Qty, i128) {
        let bot = self.bots.get(&bot_id).expect("bot exists");
        let bal = self.engine.account_balance(bot_id).expect("bot account exists");
        let total_shares = bal.free_shares + bal.reserved_shares;
        let total_cash = bal.free_cash + bal.reserved_cash;
        let pos = total_shares - bot.initial_shares;
        let equity = total_cash + (pos as i128) * (ref_price as i128) * CASH_SCALE;
        (pos, equity)
    }

    fn effective_extra_latency_ms(&self) -> u64 {
        if self.now_ns < self.latency_spike_end_ns {
            self.latency_spike_extra_ms
        } else {
            0
        }
    }

    fn effective_extra_spread(&self) -> i64 {
        if self.now_ns < self.spread_shock_end_ns {
            self.spread_shock_extra_ticks
        } else {
            0
        }
    }

    fn jitter_ns(&mut self, max_jitter_ms: u64) -> u64 {
        if max_jitter_ms == 0 {
            0
        } else {
            self.latency_rng.range_u64(max_jitter_ms + 1) * NS_PER_MS
        }
    }

    pub fn register_bot(
        &mut self,
        account_id: AccountId,
        initial_cash: i128,
        initial_shares: Qty,
        latency: BotLatencyConfig,
        risk_config: RiskConfig,
    ) -> Result<(), String> {
        if self.bots.contains_key(&account_id) || account_id <= WHALE_ACCOUNT {
            return Err(format!("account_id {account_id} reserved or already registered"));
        }
        self.engine
            .create_account(account_id, initial_cash, initial_shares)?;
        let ref_price = self.current_mid_or_mark();
        let _ = ref_price;
        let initial_equity = initial_cash;
        let mut hist = VecDeque::new();
        hist.push_back(EquityPoint {
            timestamp_ns: self.now_ns,
            net_pnl_dollars: 0.0,
            position: 0,
            total_fills: 0,
        });
        let bot = BotState {
            account_id,
            initial_shares,
            initial_cash,
            initial_equity_cash: initial_equity,
            latency,
            risk: RiskGate::new(risk_config, initial_equity),
            maker_fills: 0,
            taker_fills: 0,
            total_volume: 0,
            net_fees_cash: 0,
            orders_submitted: 0,
            orders_rejected_risk: 0,
            orders_rejected_engine: 0,
            orders_dropped_halt: 0,
            equity_history: hist,
            trace: VecDeque::new(),
            last_history_ns: self.now_ns,
        };
        self.bots.insert(account_id, bot);
        self.bot_ids.insert(account_id, ());
        Ok(())
    }

    pub fn set_bot_latency(&mut self, account_id: AccountId, latency: BotLatencyConfig) -> Result<(), String> {
        let bot = self
            .bots
            .get_mut(&account_id)
            .ok_or_else(|| format!("unknown bot {account_id}"))?;
        bot.latency = latency;
        Ok(())
    }

    pub fn set_external_feed_timestamp_ns(&mut self, ts_ns: Option<u64>) {
        self.external_feed_ns = ts_ns;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bot_submit_order(
        &mut self,
        account_id: AccountId,
        side: Side,
        order_type: OrderType,
        tif: TimeInForce,
        price: PriceTick,
        qty: Qty,
        stp: StpPolicy,
    ) -> Result<BotSubmitReceipt, String> {
        if !self.bots.contains_key(&account_id) {
            return Err(format!("unknown bot {account_id}"));
        }
        let ref_price = self.current_mid_or_mark();
        let (pos, equity) = self.bot_position_and_equity(account_id, ref_price);
        let now_ns = self.now_ns;
        let feed_ns = self.external_feed_ns;

        let (risk_res, risk_status, submit_ms, jitter_ms) = {
            let bot = self.bots.get_mut(&account_id).unwrap();
            let res = bot.risk.evaluate_order(
                side, order_type, price, qty, pos, ref_price, equity, now_ns, feed_ns,
            );
            if let Err(reason) = res {
                bot.orders_rejected_risk += 1;
                bot.push_trace(now_ns, "RISK", format!("BLOCKED: {}", reason.as_str()));
            }
            (
                res,
                bot.risk.status(),
                bot.latency.submit_latency_ms,
                bot.latency.jitter_ms,
            )
        };

        if let Err(reason) = risk_res {
            if reason == RiskRejectReason::MaxDrawdown {
                self.engine.cancel_all_for_account(account_id, now_ns);
            }
            return Ok(BotSubmitReceipt {
                queued: false,
                order_id: None,
                deliver_ns: None,
                risk_reject: Some(reason),
                risk_status,
            });
        }

        let order_id = self.alloc_order_id();
        let extra_ms = self.effective_extra_latency_ms();
        let deliver_ns = now_ns + (submit_ms + extra_ms) * NS_PER_MS + self.jitter_ns(jitter_ms);
        self.schedule(
            deliver_ns,
            ScheduledKind::BotSubmit {
                order_id,
                account_id,
                side,
                order_type,
                tif,
                price,
                qty,
                stp,
            },
        );
        if let Some(bot) = self.bots.get_mut(&account_id) {
            bot.orders_submitted += 1;
        }
        Ok(BotSubmitReceipt {
            queued: true,
            order_id: Some(order_id),
            deliver_ns: Some(deliver_ns),
            risk_reject: None,
            risk_status,
        })
    }

    pub fn bot_cancel_order(
        &mut self,
        account_id: AccountId,
        order_id: OrderId,
    ) -> Result<BotCancelReceipt, String> {
        let (cancel_ms, jitter_ms) = {
            let bot = self
                .bots
                .get(&account_id)
                .ok_or_else(|| format!("unknown bot {account_id}"))?;
            (bot.latency.cancel_latency_ms, bot.latency.jitter_ms)
        };
        let extra_ms = self.effective_extra_latency_ms();
        let deliver_ns =
            self.now_ns + (cancel_ms + extra_ms) * NS_PER_MS + self.jitter_ns(jitter_ms);
        self.schedule(
            deliver_ns,
            ScheduledKind::BotCancel {
                account_id,
                order_id,
            },
        );
        Ok(BotCancelReceipt {
            queued: true,
            deliver_ns,
        })
    }

    pub fn bot_cancel_all(&mut self, account_id: AccountId) -> Result<usize, String> {
        if !self.bots.contains_key(&account_id) {
            return Err(format!("unknown bot {account_id}"));
        }
        let open = self.engine.open_orders_for_account(account_id);
        let count = open.len();
        for (oid, ..) in open {
            let _ = self.bot_cancel_order(account_id, oid)?;
        }
        Ok(count)
    }

    pub fn trigger_kill_switch(&mut self, account_id: AccountId, reason: &str) -> Result<usize, String> {
        let now_ns = self.now_ns;
        {
            let bot = self
                .bots
                .get_mut(&account_id)
                .ok_or_else(|| format!("unknown bot {account_id}"))?;
            bot.risk
                .trigger_halt(reason, "Atomic kill-switch activated".to_string(), now_ns);
            bot.push_trace(now_ns, "HALT", format!("KILL SWITCH: {reason}"));
        }
        let events = self.engine.cancel_all_for_account(account_id, now_ns);
        Ok(events.len())
    }

    pub fn reset_risk_halt(&mut self, account_id: AccountId) -> Result<(), String> {
        if !self.bots.contains_key(&account_id) {
            return Err(format!("unknown bot {account_id}"));
        }
        let ref_price = self.current_mid_or_mark();
        let (_, equity) = self.bot_position_and_equity(account_id, ref_price);
        let now_ns = self.now_ns;
        let bot = self.bots.get_mut(&account_id).unwrap();
        bot.risk.reset_halt(equity, now_ns);
        bot.push_trace(now_ns, "PASS", "Risk halt manually reset".to_string());
        Ok(())
    }

    pub fn inject_flash_crash(&mut self, drop_ticks: i64, sweep_qty: Qty) {
        let drop = drop_ticks.max(10);
        let sweep = sweep_qty.max(50);
        self.fair_value_ticks = (self.fair_value_ticks - drop as f64).max(500.0);
        self.drift_ticks = -1.5;
        self.spread_shock_extra_ticks = self.spread_shock_extra_ticks.max(6);
        self.spread_shock_end_ns = self.spread_shock_end_ns.max(self.now_ns + 1_500 * NS_PER_MS);

        // Pull top LP bids immediately to simulate liquidity evaporation
        for (lp_idx, &lp) in LP_ACCOUNTS.iter().take(2).enumerate() {
            for lvl in 0..LP_LEVELS_PER_AGENT {
                let depth_rank = lp_idx * LP_LEVELS_PER_AGENT + lvl;
                if let Some((oid, _)) = self.lp_orders.remove(&(lp, Side::Bid, depth_rank)) {
                    self.exec_cancel(CancelRequest {
                        order_id: oid,
                        account_id: lp,
                        timestamp_ns: self.now_ns,
                    });
                }
            }
        }

        // Fire 3 staggered aggressive sell sweeps over 300 ms
        let chunk = (sweep / 3).max(10);
        for k in 0..3u64 {
            self.schedule(
                self.now_ns + k * 100 * NS_PER_MS,
                ScheduledKind::ChaosSweep {
                    side: Side::Ask,
                    qty: if k == 2 { sweep - 2 * chunk } else { chunk },
                },
            );
        }
        self.refresh_lps(true);
    }

    pub fn inject_whale_sweep(&mut self, side: Side, qty: Qty) {
        let q = qty.max(1);
        let oid = self.alloc_order_id();
        self.exec_submit(OrderRequest {
            order_id: oid,
            account_id: WHALE_ACCOUNT,
            side,
            order_type: OrderType::Market,
            tif: TimeInForce::Ioc,
            price: 0,
            qty: q,
            stp: StpPolicy::CancelOldest,
            timestamp_ns: self.now_ns,
        });
        let nudge = match side {
            Side::Bid => (q as f64 / 40.0).min(12.0),
            Side::Ask => -(q as f64 / 40.0).min(12.0),
        };
        self.fair_value_ticks = (self.fair_value_ticks + nudge).max(500.0);
    }

    pub fn inject_toxic_flow(&mut self, side: Side, duration_ms: u64, intensity: u32) {
        let dur = duration_ms.max(100);
        self.toxic_flow = Some(ToxicFlowState {
            side,
            end_ns: self.now_ns + dur * NS_PER_MS,
            intensity: intensity.clamp(1, 10),
        });
    }

    pub fn inject_latency_spike(&mut self, extra_ms: u64, duration_ms: u64) {
        self.latency_spike_extra_ms = extra_ms;
        self.latency_spike_end_ns = self.now_ns + duration_ms.max(100) * NS_PER_MS;
    }

    pub fn inject_spread_shock(&mut self, extra_spread_ticks: i64, duration_ms: u64) {
        self.spread_shock_extra_ticks = extra_spread_ticks.max(1);
        self.spread_shock_end_ns = self.now_ns + duration_ms.max(100) * NS_PER_MS;
        self.refresh_lps(true);
    }

    fn active_chaos_labels(&self) -> Vec<String> {
        let mut labels = Vec::new();
        if let Some(t) = &self.toxic_flow {
            if self.now_ns < t.end_ns {
                let s = match t.side {
                    Side::Bid => "BUY",
                    Side::Ask => "SELL",
                };
                labels.push(format!("TOXIC {s}"));
            }
        }
        if self.now_ns < self.latency_spike_end_ns {
            labels.push(format!("LAT +{}ms", self.latency_spike_extra_ms));
        }
        if self.now_ns < self.spread_shock_end_ns {
            labels.push(format!("SPREAD +{}", self.spread_shock_extra_ticks));
        }
        labels
    }

    fn evolve_fair_value(&mut self) {
        let mean_rev = 0.008 * (self.anchor_ticks - self.fair_value_ticks);
        self.drift_ticks = self.drift_ticks * 0.90 + 0.10 * mean_rev;
        let toxic_push = match &self.toxic_flow {
            Some(t) if self.now_ns < t.end_ns => {
                let dir = match t.side {
                    Side::Bid => 1.0,
                    Side::Ask => -1.0,
                };
                dir * 0.35 * (t.intensity as f64)
            }
            _ => 0.0,
        };
        let shock = self.market_rng.approx_normal() * 0.85;
        self.fair_value_ticks = (self.fair_value_ticks + self.drift_ticks + toxic_push + shock).max(500.0);
    }

    fn refresh_lps(&mut self, force_cancel_crossing: bool) {
        let fv = self.fair_value_ticks.round() as i64;
        let extra = self.effective_extra_spread();
        let half_spread = 1 + (extra / 2);

        for (lp_idx, &acct) in LP_ACCOUNTS.iter().enumerate() {
            for lvl in 0..LP_LEVELS_PER_AGENT {
                let depth_rank = lp_idx * LP_LEVELS_PER_AGENT + lvl;
                for side in [Side::Bid, Side::Ask] {
                    let target_price = match side {
                        Side::Bid => (fv - half_spread - depth_rank as i64).max(100),
                        Side::Ask => (fv + half_spread + depth_rank as i64).max(101),
                    };

                    let key = (acct, side, depth_rank);
                    let need_replace = match self.lp_orders.get(&key).copied() {
                        Some((oid, old_price)) => {
                            let alive = self.engine.order_remaining_qty(oid).is_some();
                            if !alive {
                                self.lp_orders.remove(&key);
                                true
                            } else if force_cancel_crossing || (old_price - target_price).abs() >= 1 {
                                self.exec_cancel(CancelRequest {
                                    order_id: oid,
                                    account_id: acct,
                                    timestamp_ns: self.now_ns,
                                });
                                self.lp_orders.remove(&key);
                                true
                            } else {
                                false
                            }
                        }
                        None => true,
                    };

                    if need_replace {
                        let base_qty = 24 + (depth_rank as i64) * 10;
                        let qty = base_qty + (self.market_rng.range_u64(18) as i64);
                        let oid = self.alloc_order_id();
                        let rep = self.exec_submit(OrderRequest {
                            order_id: oid,
                            account_id: acct,
                            side,
                            order_type: OrderType::Limit,
                            tif: TimeInForce::PostOnly,
                            price: target_price,
                            qty,
                            stp: StpPolicy::CancelOldest,
                            timestamp_ns: self.now_ns,
                        });
                        if rep.resting_qty > 0 {
                            self.lp_orders.insert(key, (oid, target_price));
                        }
                    }
                }
            }
        }
    }

    fn process_noise_tick(&mut self) {
        self.evolve_fair_value();
        let fv = self.fair_value_ticks.round() as i64;
        let acct = NOISE_ACCOUNTS[self.market_rng.range_u64(NOISE_ACCOUNTS.len() as u64) as usize];
        let side = if self.market_rng.range_u64(2) == 0 {
            Side::Bid
        } else {
            Side::Ask
        };
        let qty = (self.market_rng.range_u64(18) + 2) as i64;
        let roll = self.market_rng.range_u64(100);
        let oid = self.alloc_order_id();
        let (otype, tif, price) = if roll < 42 {
            // Aggressive crossing IOC
            let px = match side {
                Side::Bid => fv + 3,
                Side::Ask => (fv - 3).max(100),
            };
            (OrderType::Limit, TimeInForce::Ioc, px)
        } else if roll < 78 {
            // Tight passive order near touch (creates 1-tick spreads & queue competition)
            let offset = (self.market_rng.range_u64(3) as i64) + 1;
            let px = match side {
                Side::Bid => (fv - offset + 1).max(100),
                Side::Ask => (fv + offset - 1).max(101),
            };
            (OrderType::Limit, TimeInForce::PostOnly, px)
        } else {
            (OrderType::Market, TimeInForce::Ioc, 0)
        };

        self.exec_submit(OrderRequest {
            order_id: oid,
            account_id: acct,
            side,
            order_type: otype,
            tif,
            price,
            qty,
            stp: StpPolicy::CancelOldest,
            timestamp_ns: self.now_ns,
        });
    }

    fn process_informed_tick(&mut self) {
        let toxic_active = self
            .toxic_flow
            .as_ref()
            .filter(|t| self.now_ns < t.end_ns)
            .cloned();

        let snap = self.engine.snapshot(1);
        let (side_opt, bursts, base_qty) = if let Some(t) = toxic_active {
            (Some(t.side), t.intensity.min(4), 16 + (t.intensity as i64) * 6)
        } else {
            let fv = self.fair_value_ticks;
            if snap.best_ask.is_some_and(|ask| fv > (ask as f64) + 0.6) {
                (Some(Side::Bid), 1, 14)
            } else if snap.best_bid.is_some_and(|bid| fv < (bid as f64) - 0.6) {
                (Some(Side::Ask), 1, 14)
            } else {
                (None, 0, 0)
            }
        };

        if let Some(side) = side_opt {
            for _ in 0..bursts {
                let acct = INFORMED_ACCOUNTS
                    [self.market_rng.range_u64(INFORMED_ACCOUNTS.len() as u64) as usize];
                let qty = base_qty + (self.market_rng.range_u64(18) as i64);
                let oid = self.alloc_order_id();
                self.exec_submit(OrderRequest {
                    order_id: oid,
                    account_id: acct,
                    side,
                    order_type: OrderType::Market,
                    tif: TimeInForce::Ioc,
                    price: 0,
                    qty,
                    stp: StpPolicy::CancelOldest,
                    timestamp_ns: self.now_ns,
                });
            }
        }
    }

    fn record_md_sample(&mut self) {
        let snap = self.engine.snapshot(12);
        let mid = match (snap.best_bid, snap.best_ask) {
            (Some(b), Some(a)) => (b + a) / 2,
            _ => self.last_mark_price,
        };
        self.last_mark_price = mid;
        self.md_history.push_back(DelayedMarketView {
            timestamp_ns: self.now_ns,
            best_bid: snap.best_bid,
            best_ask: snap.best_ask,
            spread: snap.spread,
            mid_price: mid,
            last_trade_price: self.last_trade_price,
            bids: snap.bids,
            asks: snap.asks,
        });
        while self.md_history.len() > 256 {
            self.md_history.pop_front();
        }
        self.last_md_sample_ns = self.now_ns;
    }

    fn update_all_bots_health(&mut self) {
        let ref_price = self.current_mid_or_mark();
        let now_ns = self.now_ns;
        let feed_ns = self.external_feed_ns;
        let ids: Vec<AccountId> = self.bots.keys().copied().collect();

        for id in ids {
            let (pos, equity) = self.bot_position_and_equity(id, ref_price);
            let newly_halted = {
                let bot = self.bots.get_mut(&id).unwrap();
                let halted = bot.risk.update_health(pos, equity, now_ns, feed_ns);
                if now_ns.saturating_sub(bot.last_history_ns) >= 100 * NS_PER_MS || halted {
                    let net_pnl_dollars =
                        (equity - bot.initial_equity_cash) as f64 / (100.0 * CASH_SCALE as f64);
                    if bot.equity_history.len() >= 360 {
                        bot.equity_history.pop_front();
                    }
                    bot.equity_history.push_back(EquityPoint {
                        timestamp_ns: now_ns,
                        net_pnl_dollars,
                        position: pos,
                        total_fills: bot.maker_fills + bot.taker_fills,
                    });
                    bot.last_history_ns = now_ns;
                }
                if halted {
                    bot.push_trace(now_ns, "HALT", "AUTO KILL-SWITCH (MAX DRAWDOWN)".to_string());
                }
                halted
            };
            if newly_halted {
                self.engine.cancel_all_for_account(id, now_ns);
            }
        }
    }

    pub fn step(&mut self, duration_ms: u64) -> StepSummary {
        let target_ns = self.now_ns + duration_ms.max(1) * NS_PER_MS;
        let trades_before = self.engine.trade_count();

        while let Some(Reverse(item)) = self.queue.peek() {
            if item.deliver_ns > target_ns {
                break;
            }
            let item = self.queue.pop().unwrap().0;
            self.now_ns = item.deliver_ns;

            match item.kind {
                ScheduledKind::BotSubmit {
                    order_id,
                    account_id,
                    side,
                    order_type,
                    tif,
                    price,
                    qty,
                    stp,
                } => {
                    let is_halted = self
                        .bots
                        .get(&account_id)
                        .is_some_and(|b| b.risk.is_halted());
                    if is_halted {
                        if let Some(bot) = self.bots.get_mut(&account_id) {
                            bot.orders_dropped_halt += 1;
                        }
                        continue;
                    }
                    let rep = self.exec_submit(OrderRequest {
                        order_id,
                        account_id,
                        side,
                        order_type,
                        tif,
                        price,
                        qty,
                        stp,
                        timestamp_ns: self.now_ns,
                    });
                    if !rep.accepted {
                        if let Some(bot) = self.bots.get_mut(&account_id) {
                            bot.orders_rejected_engine += 1;
                            if let Some(r) = rep.reject_reason {
                                bot.push_trace(self.now_ns, "REJ", r.as_str().to_string());
                            }
                        }
                    }
                }
                ScheduledKind::BotCancel {
                    account_id,
                    order_id,
                } => {
                    self.exec_cancel(CancelRequest {
                        order_id,
                        account_id,
                        timestamp_ns: self.now_ns,
                    });
                }
                ScheduledKind::ChaosSweep { side, qty } => {
                    let oid = self.alloc_order_id();
                    self.exec_submit(OrderRequest {
                        order_id: oid,
                        account_id: WHALE_ACCOUNT,
                        side,
                        order_type: OrderType::Market,
                        tif: TimeInForce::Ioc,
                        price: 0,
                        qty,
                        stp: StpPolicy::CancelOldest,
                        timestamp_ns: self.now_ns,
                    });
                }
                ScheduledKind::LpRefresh => {
                    self.refresh_lps(false);
                    self.schedule(self.now_ns + LP_REFRESH_NS, ScheduledKind::LpRefresh);
                }
                ScheduledKind::NoiseTick => {
                    self.process_noise_tick();
                    self.schedule(self.now_ns + NOISE_INTERVAL_NS, ScheduledKind::NoiseTick);
                }
                ScheduledKind::InformedTick => {
                    self.process_informed_tick();
                    self.schedule(
                        self.now_ns + INFORMED_INTERVAL_NS,
                        ScheduledKind::InformedTick,
                    );
                }
            }

            if self.now_ns.saturating_sub(self.last_md_sample_ns) >= MD_SAMPLE_INTERVAL_NS {
                self.record_md_sample();
            }
        }

        self.now_ns = target_ns;
        if let Some(t) = &self.toxic_flow {
            if self.now_ns >= t.end_ns {
                self.toxic_flow = None;
            }
        }
        self.record_md_sample();
        self.update_all_bots_health();

        let snap = self.engine.snapshot(1);
        let mid_price = match (snap.best_bid, snap.best_ask) {
            (Some(b), Some(a)) => (b + a) / 2,
            _ => self.last_mark_price,
        };
        let risk_statuses = self
            .bots
            .iter()
            .map(|(&id, b)| (id, b.risk.status()))
            .collect();

        StepSummary {
            now_ns: self.now_ns,
            mid_price,
            fair_value_ticks: self.fair_value_ticks,
            best_bid: snap.best_bid,
            best_ask: snap.best_ask,
            spread: snap.spread,
            trades_in_step: self.engine.trade_count() - trades_before,
            active_chaos: self.active_chaos_labels(),
            risk_statuses,
        }
    }

    pub fn bot_market_view(&self, bot_id: AccountId) -> Result<DelayedMarketView, String> {
        let bot = self
            .bots
            .get(&bot_id)
            .ok_or_else(|| format!("unknown bot {bot_id}"))?;
        let delay_ns = (bot.latency.market_data_delay_ms + self.effective_extra_latency_ms()) * NS_PER_MS;
        let cutoff = self.now_ns.saturating_sub(delay_ns);
        let chosen = self
            .md_history
            .iter()
            .rev()
            .find(|v| v.timestamp_ns <= cutoff)
            .or_else(|| self.md_history.front())
            .cloned()
            .expect("md_history initialized");
        Ok(chosen)
    }

    pub fn bot_open_orders(&self, bot_id: AccountId) -> Vec<BotOpenOrder> {
        self.engine
            .open_orders_for_account(bot_id)
            .into_iter()
            .map(
                |(order_id, side, price, initial_qty, remaining_qty, ahead_qty, ahead_orders, timestamp_ns)| {
                    BotOpenOrder {
                        order_id,
                        side,
                        price,
                        initial_qty,
                        remaining_qty,
                        ahead_qty,
                        ahead_orders,
                        timestamp_ns,
                    }
                },
            )
            .collect()
    }

    pub fn bot_stats(&self, bot_id: AccountId, history_limit: usize) -> Option<BotStats> {
        let bot = self.bots.get(&bot_id)?;
        let bal = self.engine.account_balance(bot_id)?;
        let ref_price = self.current_mid_or_mark();
        let total_shares = bal.free_shares + bal.reserved_shares;
        let total_cash = bal.free_cash + bal.reserved_cash;
        let current_equity = total_cash + ((total_shares - bot.initial_shares) as i128) * (ref_price as i128) * CASH_SCALE;
        let resting_orders = self.engine.open_orders_for_account(bot_id).len();

        let h_start = bot.equity_history.len().saturating_sub(history_limit);
        let equity_history = bot.equity_history.iter().skip(h_start).cloned().collect();
        let trace = bot.trace.iter().cloned().collect();

        Some(BotStats {
            account_id: bot.account_id,
            initial_equity_cash: bot.initial_equity_cash,
            current_equity_cash: current_equity,
            net_pnl_cash: current_equity - bot.initial_equity_cash,
            realized_cash_delta: total_cash - bot.initial_cash,
            position: total_shares - bot.initial_shares,
            free_cash: bal.free_cash,
            reserved_cash: bal.reserved_cash,
            free_shares: bal.free_shares,
            reserved_shares: bal.reserved_shares,
            maker_fills: bot.maker_fills,
            taker_fills: bot.taker_fills,
            total_fills: bot.maker_fills + bot.taker_fills,
            total_volume: bot.total_volume,
            net_fees_cash: bot.net_fees_cash,
            orders_submitted: bot.orders_submitted,
            orders_rejected_risk: bot.orders_rejected_risk,
            orders_rejected_engine: bot.orders_rejected_engine,
            orders_dropped_halt: bot.orders_dropped_halt,
            resting_orders,
            risk_status: bot.risk.status(),
            equity_history,
            trace,
        })
    }

    pub fn risk_snapshot(&self, bot_id: AccountId) -> Option<RiskSnapshot> {
        self.bots.get(&bot_id).map(|b| b.risk.snapshot(self.now_ns))
    }

    pub fn latency_summary(&self) -> LatencySummary {
        let mut buckets = [0u32; 7];
        let mut sorted: Vec<u64> = self.match_latencies_ns.iter().copied().collect();
        for &ns in &sorted {
            let us = ns as f64 / 1000.0;
            let idx = if us < 0.5 {
                0
            } else if us < 1.0 {
                1
            } else if us < 2.0 {
                2
            } else if us < 5.0 {
                3
            } else if us < 10.0 {
                4
            } else if us < 25.0 {
                5
            } else {
                6
            };
            buckets[idx] += 1;
        }
        sorted.sort_unstable();
        let pct = |p: f64| -> f64 {
            if sorted.is_empty() {
                0.0
            } else {
                let i = ((sorted.len() - 1) as f64 * p).round() as usize;
                sorted[i] as f64 / 1000.0
            }
        };
        let engine_ops_per_sec = if self.total_engine_time_ns > 0 {
            (self.total_engine_ops as f64) * 1e9 / (self.total_engine_time_ns as f64)
        } else {
            0.0
        };
        LatencySummary {
            sample_count: sorted.len(),
            p50_us: pct(0.50),
            p95_us: pct(0.95),
            p99_us: pct(0.99),
            max_us: sorted.last().copied().unwrap_or(0) as f64 / 1000.0,
            buckets,
            total_ops: self.total_engine_ops,
            engine_ops_per_sec,
        }
    }

    pub fn hud_snapshot(
        &self,
        bot_id: Option<AccountId>,
        depth: usize,
        tape_limit: usize,
        candle_limit: usize,
        history_limit: usize,
    ) -> HudSnapshot {
        let book = self.engine.snapshot(depth);
        let mid_price = match (book.best_bid, book.best_ask) {
            (Some(b), Some(a)) => (b + a) / 2,
            _ => self.last_mark_price,
        };
        let t_start = self.tape.len().saturating_sub(tape_limit);
        let tape = self.tape.iter().skip(t_start).rev().cloned().collect();

        let mut all_candles: Vec<Candle> = self.candles.iter().copied().collect();
        if let Some(c) = self.current_candle {
            all_candles.push(c);
        }
        let c_start = all_candles.len().saturating_sub(candle_limit);
        let candles = all_candles.into_iter().skip(c_start).collect();

        let (bot_stats, bot_open_orders, risk) = match bot_id {
            Some(id) => (
                self.bot_stats(id, history_limit),
                self.bot_open_orders(id),
                self.risk_snapshot(id),
            ),
            None => (None, Vec::new(), None),
        };

        HudSnapshot {
            now_ns: self.now_ns,
            mid_price,
            fair_value_ticks: self.fair_value_ticks,
            last_trade_price: self.last_trade_price,
            best_bid: book.best_bid,
            best_ask: book.best_ask,
            spread: book.spread,
            bids: book.bids,
            asks: book.asks,
            tape,
            candles,
            latency: self.latency_summary(),
            seq_id: self.engine.seq_id(),
            trade_count: self.engine.trade_count(),
            resting_orders: self.engine.resting_orders(),
            exchange_fee_pool: self.engine.exchange_fee_pool(),
            active_chaos: self.active_chaos_labels(),
            bot_stats,
            bot_open_orders,
            risk,
            invariants_ok: self.engine.verify_invariants().is_ok(),
        }
    }

    #[inline]
    pub fn fees(&self) -> FeeSchedule {
        self.fees
    }

    #[inline]
    pub fn now_ns(&self) -> u64 {
        self.now_ns
    }

    #[inline]
    pub fn verify_invariants(&self) -> Result<(), String> {
        self.engine.verify_invariants()
    }

    #[inline]
    pub fn state_hash(&self) -> u64 {
        self.engine.state_hash()
    }

    #[inline]
    pub fn flush_wal(&mut self) -> io::Result<()> {
        self.engine.flush_wal()
    }

    #[inline]
    pub fn trade_count(&self) -> u64 {
        self.engine.trade_count()
    }
}