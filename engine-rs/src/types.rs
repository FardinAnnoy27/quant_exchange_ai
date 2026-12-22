pub type OrderId = u64;
pub type AccountId = u32;
pub type PriceTick = i64;
pub type Qty = i64;
pub type SeqId = u64;
pub type TimestampNs = u64;

/// 1 tick * 1 lot notional = 10_000 cash units.
/// This allows exact integer representation of 1 bps (0.01%) fees/rebates with zero rounding drift.
pub const CASH_SCALE: i128 = 10_000;

#[inline]
pub fn ticks_to_cash(price: PriceTick, qty: Qty) -> Option<i128> {
    (price as i128)
        .checked_mul(qty as i128)?
        .checked_mul(CASH_SCALE)
}

#[inline]
pub fn dollars_to_cash(dollars: i64) -> Option<i128> {
    (dollars as i128).checked_mul(100)?.checked_mul(CASH_SCALE)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(u8)]
pub enum Side {
    Bid = 0,
    Ask = 1,
}

impl Side {
    #[inline]
    pub fn opposite(self) -> Self {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Side::Bid),
            1 => Some(Side::Ask),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bid" | "buy" | "b" => Some(Side::Bid),
            "ask" | "sell" | "s" => Some(Side::Ask),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OrderType {
    Limit = 0,
    Market = 1,
}

impl OrderType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(OrderType::Limit),
            1 => Some(OrderType::Market),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "limit" | "lmt" => Some(OrderType::Limit),
            "market" | "mkt" => Some(OrderType::Market),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TimeInForce {
    Gtc = 0,
    Ioc = 1,
    Fok = 2,
    PostOnly = 3,
}

impl TimeInForce {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(TimeInForce::Gtc),
            1 => Some(TimeInForce::Ioc),
            2 => Some(TimeInForce::Fok),
            3 => Some(TimeInForce::PostOnly),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "gtc" => Some(TimeInForce::Gtc),
            "ioc" => Some(TimeInForce::Ioc),
            "fok" => Some(TimeInForce::Fok),
            "post_only" | "postonly" | "alo" => Some(TimeInForce::PostOnly),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum StpPolicy {
    CancelNewest = 0,
    CancelOldest = 1,
    CancelBoth = 2,
    Allow = 3,
}

impl StpPolicy {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(StpPolicy::CancelNewest),
            1 => Some(StpPolicy::CancelOldest),
            2 => Some(StpPolicy::CancelBoth),
            3 => Some(StpPolicy::Allow),
            _ => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "cancel_newest" | "newest" | "cn" => Some(StpPolicy::CancelNewest),
            "cancel_oldest" | "oldest" | "co" => Some(StpPolicy::CancelOldest),
            "cancel_both" | "both" | "cb" => Some(StpPolicy::CancelBoth),
            "allow" | "none" => Some(StpPolicy::Allow),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FeeSchedule {
    pub maker_fee_bps: i64,
    pub taker_fee_bps: i64,
}

impl FeeSchedule {
    pub fn new(maker_fee_bps: i64, taker_fee_bps: i64) -> Result<Self, &'static str> {
        if !(-9_999..=9_999).contains(&maker_fee_bps) {
            return Err("maker_fee_bps must be within [-9999, 9999]");
        }
        if !(-9_999..=9_999).contains(&taker_fee_bps) {
            return Err("taker_fee_bps must be within [-9999, 9999]");
        }
        Ok(Self {
            maker_fee_bps,
            taker_fee_bps,
        })
    }

    #[inline]
    pub fn limit_reserve_rate_bps(self) -> i64 {
        self.maker_fee_bps.max(self.taker_fee_bps).max(0)
    }

    #[inline]
    pub fn market_taker_reserve_rate_bps(self) -> i64 {
        self.taker_fee_bps.max(0)
    }
}

impl Default for FeeSchedule {
    fn default() -> Self {
        Self {
            maker_fee_bps: 0,
            taker_fee_bps: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RejectReason {
    InvalidPrice,
    InvalidQty,
    InvalidOrderTypeTif,
    DuplicateOrderId,
    UnknownAccount,
    InsufficientFunds,
    InsufficientShares,
    WouldCrossPostOnly,
    UnfilledFok,
    NoLiquidityMarket,
    UnknownOrder,
    NotOrderOwner,
    ArithmeticOverflow,
}

impl RejectReason {
    pub fn as_str(self) -> &'static str {
        match self {
            RejectReason::InvalidPrice => "INVALID_PRICE",
            RejectReason::InvalidQty => "INVALID_QTY",
            RejectReason::InvalidOrderTypeTif => "INVALID_ORDER_TYPE_TIF",
            RejectReason::DuplicateOrderId => "DUPLICATE_ORDER_ID",
            RejectReason::UnknownAccount => "UNKNOWN_ACCOUNT",
            RejectReason::InsufficientFunds => "INSUFFICIENT_FUNDS",
            RejectReason::InsufficientShares => "INSUFFICIENT_SHARES",
            RejectReason::WouldCrossPostOnly => "WOULD_CROSS_POST_ONLY",
            RejectReason::UnfilledFok => "UNFILLED_FOK",
            RejectReason::NoLiquidityMarket => "NO_LIQUIDITY_MARKET",
            RejectReason::UnknownOrder => "UNKNOWN_ORDER",
            RejectReason::NotOrderOwner => "NOT_ORDER_OWNER",
            RejectReason::ArithmeticOverflow => "ARITHMETIC_OVERFLOW",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CancelReason {
    UserRequested,
    IocRemainder,
    StpCancelNewest,
    StpCancelOldest,
    StpCancelBoth,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct OrderRequest {
    pub order_id: OrderId,
    pub account_id: AccountId,
    pub side: Side,
    pub order_type: OrderType,
    pub tif: TimeInForce,
    pub price: PriceTick,
    pub qty: Qty,
    pub stp: StpPolicy,
    pub timestamp_ns: TimestampNs,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CancelRequest {
    pub order_id: OrderId,
    pub account_id: AccountId,
    pub timestamp_ns: TimestampNs,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Fill {
    pub seq_id: SeqId,
    pub trade_id: u64,
    pub price: PriceTick,
    pub qty: Qty,
    pub maker_order_id: OrderId,
    pub taker_order_id: OrderId,
    pub maker_account_id: AccountId,
    pub taker_account_id: AccountId,
    pub taker_side: Side,
    pub maker_fee: i128,
    pub taker_fee: i128,
    pub timestamp_ns: TimestampNs,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EngineEvent {
    OrderAccepted {
        seq_id: SeqId,
        order_id: OrderId,
        account_id: AccountId,
        side: Side,
        price: PriceTick,
        qty: Qty,
        timestamp_ns: TimestampNs,
    },
    OrderRejected {
        seq_id: SeqId,
        order_id: OrderId,
        account_id: AccountId,
        reason: RejectReason,
        timestamp_ns: TimestampNs,
    },
    TradeExecuted(Fill),
    OrderCancelled {
        seq_id: SeqId,
        order_id: OrderId,
        account_id: AccountId,
        remaining_qty: Qty,
        reason: CancelReason,
        timestamp_ns: TimestampNs,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OrderReport {
    pub accepted: bool,
    pub reject_reason: Option<RejectReason>,
    pub filled_qty: Qty,
    pub resting_qty: Qty,
    pub notional_filled: i128,
    pub fills: Vec<Fill>,
    pub events: Vec<EngineEvent>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PriceLevelSnapshot {
    pub price: PriceTick,
    pub qty: i128,
    pub order_count: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BookSnapshot {
    pub best_bid: Option<PriceTick>,
    pub best_ask: Option<PriceTick>,
    pub spread: Option<PriceTick>,
    pub bids: Vec<PriceLevelSnapshot>,
    pub asks: Vec<PriceLevelSnapshot>,
}