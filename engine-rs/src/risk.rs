use std::collections::VecDeque;

use crate::types::{OrderType, PriceTick, Qty, Side};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RiskStatus {
    Pass,
    Warn,
    Halt,
}

impl RiskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            RiskStatus::Pass => "PASS",
            RiskStatus::Warn => "WARN",
            RiskStatus::Halt => "HALT",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RiskRejectReason {
    Halted,
    InvalidQty,
    MaxOrderQty,
    MaxPosition,
    FatFingerCollar,
    RateLimitExceeded,
    MaxDrawdown,
    StaleFeed,
}

impl RiskRejectReason {
    pub fn as_str(self) -> &'static str {
        match self {
            RiskRejectReason::Halted => "RISK_HALTED",
            RiskRejectReason::InvalidQty => "INVALID_QTY",
            RiskRejectReason::MaxOrderQty => "MAX_ORDER_QTY",
            RiskRejectReason::MaxPosition => "MAX_POSITION_LIMIT",
            RiskRejectReason::FatFingerCollar => "FAT_FINGER_COLLAR",
            RiskRejectReason::RateLimitExceeded => "RATE_LIMIT_EXCEEDED",
            RiskRejectReason::MaxDrawdown => "MAX_DRAWDOWN_KILL_SWITCH",
            RiskRejectReason::StaleFeed => "STALE_MARKET_FEED",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RiskConfig {
    pub max_order_qty: Qty,
    pub max_position_abs: Qty,
    pub warn_position_pct: u32,
    pub max_price_collar_bps: i64,
    pub max_orders_per_sec: u32,
    pub max_drawdown_cash: i128,
    pub warn_drawdown_pct: u32,
    pub max_stale_feed_ns: u64,
}

impl Default for RiskConfig {
    fn default() -> Self {
        Self {
            max_order_qty: 100,
            max_position_abs: 150,
            warn_position_pct: 75,
            max_price_collar_bps: 500, // +/- 5%
            max_orders_per_sec: 40,
            max_drawdown_cash: 2_500_i128 * 100 * crate::types::CASH_SCALE,
            warn_drawdown_pct: 60,
            max_stale_feed_ns: 3_000_000_000, // 3 s
        }
    }
}

#[derive(Clone, Debug)]
pub struct RiskEvent {
    pub timestamp_ns: u64,
    pub status: RiskStatus,
    pub code: String,
    pub detail: String,
}

#[derive(Clone, Debug)]
pub struct RiskSnapshot {
    pub status: RiskStatus,
    pub halt_reason: Option<String>,
    pub reasons: Vec<String>,
    pub peak_equity_cash: i128,
    pub drawdown_cash: i128,
    pub orders_last_sec: u32,
    pub events: Vec<RiskEvent>,
}

#[derive(Debug)]
pub struct RiskGate {
    pub config: RiskConfig,
    halted: bool,
    halt_reason: Option<String>,
    warn_reasons: Vec<String>,
    peak_equity_cash: i128,
    current_drawdown_cash: i128,
    order_timestamps_ns: VecDeque<u64>,
    events: VecDeque<RiskEvent>,
}

impl RiskGate {
    const MAX_EVENTS: usize = 64;

    pub fn new(config: RiskConfig, initial_equity_cash: i128) -> Self {
        Self {
            config,
            halted: false,
            halt_reason: None,
            warn_reasons: Vec::new(),
            peak_equity_cash: initial_equity_cash,
            current_drawdown_cash: 0,
            order_timestamps_ns: VecDeque::new(),
            events: VecDeque::new(),
        }
    }

    #[inline]
    pub fn is_halted(&self) -> bool {
        self.halted
    }

    #[inline]
    pub fn status(&self) -> RiskStatus {
        if self.halted {
            RiskStatus::Halt
        } else if !self.warn_reasons.is_empty() {
            RiskStatus::Warn
        } else {
            RiskStatus::Pass
        }
    }

    fn push_event(&mut self, timestamp_ns: u64, status: RiskStatus, code: &str, detail: String) {
        if self.events.len() >= Self::MAX_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(RiskEvent {
            timestamp_ns,
            status,
            code: code.to_string(),
            detail,
        });
    }

    fn prune_rate_window(&mut self, now_ns: u64) {
        while let Some(&ts) = self.order_timestamps_ns.front() {
            if now_ns.saturating_sub(ts) >= 1_000_000_000 {
                self.order_timestamps_ns.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn trigger_halt(&mut self, reason: &str, detail: String, now_ns: u64) {
        if !self.halted {
            self.halted = true;
            self.halt_reason = Some(reason.to_string());
            self.warn_reasons.clear();
            self.push_event(now_ns, RiskStatus::Halt, reason, detail);
        }
    }

    pub fn reset_halt(&mut self, current_equity_cash: i128, now_ns: u64) {
        self.halted = false;
        self.halt_reason = None;
        self.warn_reasons.clear();
        self.peak_equity_cash = current_equity_cash;
        self.current_drawdown_cash = 0;
        self.order_timestamps_ns.clear();
        self.push_event(
            now_ns,
            RiskStatus::Pass,
            "MANUAL_RESET",
            "Risk gate reset and peak equity re-anchored".to_string(),
        );
    }

    fn update_drawdown(&mut self, equity_cash: i128, now_ns: u64) -> bool {
        if equity_cash > self.peak_equity_cash {
            self.peak_equity_cash = equity_cash;
        }
        self.current_drawdown_cash = self.peak_equity_cash.saturating_sub(equity_cash);
        if self.config.max_drawdown_cash > 0
            && self.current_drawdown_cash >= self.config.max_drawdown_cash
        {
            let dd_dollars =
                self.current_drawdown_cash as f64 / (100.0 * crate::types::CASH_SCALE as f64);
            let max_dollars =
                self.config.max_drawdown_cash as f64 / (100.0 * crate::types::CASH_SCALE as f64);
            self.trigger_halt(
                RiskRejectReason::MaxDrawdown.as_str(),
                format!("Drawdown ${dd_dollars:.2} >= limit ${max_dollars:.2}"),
                now_ns,
            );
            return true;
        }
        false
    }

    pub fn evaluate_order(
        &mut self,
        side: Side,
        order_type: OrderType,
        price: PriceTick,
        qty: Qty,
        current_pos: Qty,
        ref_price: PriceTick,
        equity_cash: i128,
        now_ns: u64,
        last_feed_ns: Option<u64>,
    ) -> Result<(), RiskRejectReason> {
        if self.update_drawdown(equity_cash, now_ns) {
            return Err(RiskRejectReason::MaxDrawdown);
        }
        if self.halted {
            return Err(RiskRejectReason::Halted);
        }
        if let Some(feed_ns) = last_feed_ns {
            if self.config.max_stale_feed_ns > 0
                && now_ns.saturating_sub(feed_ns) > self.config.max_stale_feed_ns
            {
                self.push_event(
                    now_ns,
                    RiskStatus::Warn,
                    RiskRejectReason::StaleFeed.as_str(),
                    format!("Feed age {} ms", now_ns.saturating_sub(feed_ns) / 1_000_000),
                );
                return Err(RiskRejectReason::StaleFeed);
            }
        }
        if qty <= 0 {
            return Err(RiskRejectReason::InvalidQty);
        }
        if qty > self.config.max_order_qty {
            self.push_event(
                now_ns,
                RiskStatus::Warn,
                RiskRejectReason::MaxOrderQty.as_str(),
                format!("qty {qty} > max {}", self.config.max_order_qty),
            );
            return Err(RiskRejectReason::MaxOrderQty);
        }

        // Allow risk-reducing orders even when at or beyond position cap.
        let projected_pos = match side {
            Side::Bid => (current_pos as i128) + (qty as i128),
            Side::Ask => (current_pos as i128) - (qty as i128),
        };
        let abs_curr = (current_pos as i128).abs();
        let abs_proj = projected_pos.abs();
        if abs_proj > self.config.max_position_abs as i128 && abs_proj > abs_curr {
            self.push_event(
                now_ns,
                RiskStatus::Warn,
                RiskRejectReason::MaxPosition.as_str(),
                format!(
                    "projected pos {projected_pos} exceeds +/-{}",
                    self.config.max_position_abs
                ),
            );
            return Err(RiskRejectReason::MaxPosition);
        }

        if order_type == OrderType::Limit && ref_price > 0 && self.config.max_price_collar_bps > 0 {
            let diff = ((price as i128) - (ref_price as i128)).abs();
            let max_diff = ((ref_price as i128) * (self.config.max_price_collar_bps as i128)) / 10_000;
            if diff > max_diff {
                self.push_event(
                    now_ns,
                    RiskStatus::Warn,
                    RiskRejectReason::FatFingerCollar.as_str(),
                    format!("price {price} outside collar around {ref_price} (+/-{} bps)", self.config.max_price_collar_bps),
                );
                return Err(RiskRejectReason::FatFingerCollar);
            }
        }

        self.prune_rate_window(now_ns);
        if self.config.max_orders_per_sec > 0
            && self.order_timestamps_ns.len() >= self.config.max_orders_per_sec as usize
        {
            self.push_event(
                now_ns,
                RiskStatus::Warn,
                RiskRejectReason::RateLimitExceeded.as_str(),
                format!("{} orders/sec >= limit", self.config.max_orders_per_sec),
            );
            return Err(RiskRejectReason::RateLimitExceeded);
        }

        self.order_timestamps_ns.push_back(now_ns);
        Ok(())
    }

    /// Refreshes PASS / WARN / HALT state. Returns `true` if a new Kill-Switch halt fired.
    pub fn update_health(
        &mut self,
        current_pos: Qty,
        equity_cash: i128,
        now_ns: u64,
        last_feed_ns: Option<u64>,
    ) -> bool {
        let newly_halted = self.update_drawdown(equity_cash, now_ns);
        if newly_halted || self.halted {
            return newly_halted;
        }

        self.prune_rate_window(now_ns);
        self.warn_reasons.clear();

        if self.config.max_position_abs > 0 {
            let pct = ((current_pos as i128).abs() * 100) / (self.config.max_position_abs as i128);
            if pct >= self.config.warn_position_pct as i128 {
                self.warn_reasons.push(format!("POS {pct}%"));
            }
        }
        if self.config.max_drawdown_cash > 0 {
            let pct = (self.current_drawdown_cash * 100) / self.config.max_drawdown_cash;
            if pct >= self.config.warn_drawdown_pct as i128 {
                self.warn_reasons.push(format!("DD {pct}%"));
            }
        }
        if self.config.max_orders_per_sec > 0 {
            let pct = (self.order_timestamps_ns.len() * 100) / (self.config.max_orders_per_sec as usize);
            if pct >= 80 {
                self.warn_reasons.push(format!("RATE {pct}%"));
            }
        }
        if let Some(feed_ns) = last_feed_ns {
            let age = now_ns.saturating_sub(feed_ns);
            if self.config.max_stale_feed_ns > 0 && age * 2 >= self.config.max_stale_feed_ns {
                self.warn_reasons.push(format!("FEED {}ms", age / 1_000_000));
            }
        }
        false
    }

    pub fn snapshot(&self, now_ns: u64) -> RiskSnapshot {
        let orders_last_sec = self
            .order_timestamps_ns
            .iter()
            .filter(|&&ts| now_ns.saturating_sub(ts) < 1_000_000_000)
            .count() as u32;
        let reasons = if let Some(h) = &self.halt_reason {
            vec![h.clone()]
        } else {
            self.warn_reasons.clone()
        };
        RiskSnapshot {
            status: self.status(),
            halt_reason: self.halt_reason.clone(),
            reasons,
            peak_equity_cash: self.peak_equity_cash,
            drawdown_cash: self.current_drawdown_cash,
            orders_last_sec,
            events: self.events.iter().cloned().collect(),
        }
    }
}