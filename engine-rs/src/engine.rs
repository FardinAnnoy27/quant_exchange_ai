use std::collections::{BTreeMap, HashSet};
use std::io;
use std::path::Path;

use crate::book::OrderBook;
use crate::ledger::{AccountBalance, Ledger};
use crate::types::{
    AccountId, BookSnapshot, CancelReason, CancelRequest, EngineEvent, FeeSchedule, Fill, OrderId,
    OrderReport, OrderRequest, OrderType, PriceTick, Qty, RejectReason, SeqId, Side, StpPolicy,
    TimeInForce, TimestampNs,
};
use crate::wal::{read_wal, WalCommand, WalWriter};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct MatchPreview {
    fillable_qty: Qty,
    buyer_reserve_cash: i128,
    overflow: bool,
}

pub struct MatchingEngine {
    book: OrderBook,
    ledger: Ledger,
    fees: FeeSchedule,
    seen_order_ids: HashSet<OrderId>,
    seq_id: SeqId,
    trade_id: u64,
    wal: Option<WalWriter>,
}

impl MatchingEngine {
    pub fn new(fees: FeeSchedule) -> Self {
        Self {
            book: OrderBook::new(),
            ledger: Ledger::new(),
            fees,
            seen_order_ids: HashSet::new(),
            seq_id: 0,
            trade_id: 0,
            wal: None,
        }
    }

    pub fn with_wal<P: AsRef<Path>>(fees: FeeSchedule, wal_path: P) -> io::Result<Self> {
        let mut eng = Self::new(fees);
        eng.wal = Some(WalWriter::create(wal_path)?);
        Ok(eng)
    }

    #[inline]
    fn next_seq(&mut self) -> SeqId {
        self.seq_id += 1;
        self.seq_id
    }

    #[inline]
    fn next_trade_id(&mut self) -> u64 {
        self.trade_id += 1;
        self.trade_id
    }

    pub fn create_account(
        &mut self,
        account_id: AccountId,
        initial_cash: i128,
        initial_shares: Qty,
    ) -> Result<(), String> {
        self.ledger
            .create_account(account_id, initial_cash, initial_shares)?;
        if let Some(wal) = &mut self.wal {
            wal.append(&WalCommand::CreateAccount {
                account_id,
                initial_cash,
                initial_shares,
            })
            .map_err(|e| format!("WAL append failed: {e}"))?;
        }
        Ok(())
    }

    pub fn submit_order(&mut self, req: OrderRequest) -> OrderReport {
        if let Some(wal) = &mut self.wal {
            let _ = wal.append(&WalCommand::SubmitOrder(req));
        }
        self.apply_submit(req)
    }

    fn apply_submit(&mut self, req: OrderRequest) -> OrderReport {
        let mut report = OrderReport::default();

        // 1) Basic validation
        if req.qty <= 0 {
            return self.reject(req, RejectReason::InvalidQty, report);
        }
        match (req.order_type, req.tif) {
            (OrderType::Limit, _) => {
                if req.price <= 0 {
                    return self.reject(req, RejectReason::InvalidPrice, report);
                }
            }
            (OrderType::Market, TimeInForce::Ioc | TimeInForce::Fok) => {}
            (OrderType::Market, TimeInForce::Gtc | TimeInForce::PostOnly) => {
                return self.reject(req, RejectReason::InvalidOrderTypeTif, report);
            }
        }
        if self.seen_order_ids.contains(&req.order_id) {
            return self.reject(req, RejectReason::DuplicateOrderId, report);
        }
        if !self.ledger.has_account(req.account_id) {
            return self.reject(req, RejectReason::UnknownAccount, report);
        }

        // 2) Order-type specific pre-checks (no state mutation yet)
        if req.order_type == OrderType::Limit
            && req.tif == TimeInForce::PostOnly
            && self.book.would_cross(req.side, req.price)
        {
            return self.reject(req, RejectReason::WouldCrossPostOnly, report);
        }

        if req.order_type == OrderType::Market
            && self.book.best_price(req.side.opposite()).is_none()
        {
            return self.reject(req, RejectReason::NoLiquidityMarket, report);
        }

        let needs_preview =
            req.tif == TimeInForce::Fok || (req.order_type == OrderType::Market && req.side == Side::Bid);
        let preview = if needs_preview {
            let p = self.preview_match(&req);
            if p.overflow {
                return self.reject(req, RejectReason::ArithmeticOverflow, report);
            }
            if req.tif == TimeInForce::Fok && p.fillable_qty < req.qty {
                return self.reject(req, RejectReason::UnfilledFok, report);
            }
            Some(p)
        } else {
            None
        };

        // 3) Pre-trade balance reservation
        let taker_reserve_rate_bps = match req.order_type {
            OrderType::Limit => self.fees.limit_reserve_rate_bps(),
            OrderType::Market => self.fees.market_taker_reserve_rate_bps(),
        };

        let mut taker_reserved_cash_left: i128 = 0;
        let mut taker_reserved_shares_left: Qty = 0;

        match req.side {
            Side::Bid => {
                let reserve_needed = match req.order_type {
                    OrderType::Limit => {
                        match Ledger::compute_bid_reserve(req.price, req.qty, taker_reserve_rate_bps) {
                            Ok(v) => v,
                            Err(r) => return self.reject(req, r, report),
                        }
                    }
                    OrderType::Market => preview.expect("market buy preview").buyer_reserve_cash,
                };
                if let Err(r) = self.ledger.reserve_cash(req.account_id, reserve_needed) {
                    return self.reject(req, r, report);
                }
                taker_reserved_cash_left = reserve_needed;
            }
            Side::Ask => {
                if let Err(r) = self.ledger.reserve_shares(req.account_id, req.qty) {
                    return self.reject(req, r, report);
                }
                taker_reserved_shares_left = req.qty;
            }
        }

        // Mark order_id seen and emit Accepted
        self.seen_order_ids.insert(req.order_id);
        let accepted_price = if req.order_type == OrderType::Limit {
            req.price
        } else {
            0
        };
        let acc_seq = self.next_seq();
        report.accepted = true;
        report.events.push(EngineEvent::OrderAccepted {
            seq_id: acc_seq,
            order_id: req.order_id,
            account_id: req.account_id,
            side: req.side,
            price: accepted_price,
            qty: req.qty,
            timestamp_ns: req.timestamp_ns,
        });

        // 4) Execute matching loop (strict Price-Time FIFO)
        let mut remaining_qty = req.qty;
        let mut stp_cancelled_taker = false;
        let mut stp_cancel_reason = CancelReason::StpCancelNewest;

        let opposing_side = req.side.opposite();

        'match_loop: while remaining_qty > 0 {
            let Some((best_price, head_idx)) = self.book.head_of_side(opposing_side) else {
                break;
            };

            if req.order_type == OrderType::Limit {
                let crosses = match req.side {
                    Side::Bid => req.price >= best_price,
                    Side::Ask => req.price <= best_price,
                };
                if !crosses {
                    break;
                }
            }

            let mut curr_idx = head_idx;
            while curr_idx != crate::book::NONE && remaining_qty > 0 {
                let (maker_id, maker_acct, maker_rem, maker_reserve_bps, next_idx) = {
                    let node = self.book.node_at(curr_idx).expect("valid maker node");
                    (
                        node.order_id,
                        node.account_id,
                        node.remaining_qty,
                        node.reserve_rate_bps,
                        node.next,
                    )
                };

                // Self-Trade Prevention
                if maker_acct == req.account_id && req.stp != StpPolicy::Allow {
                    match req.stp {
                        StpPolicy::CancelNewest => {
                            stp_cancelled_taker = true;
                            stp_cancel_reason = CancelReason::StpCancelNewest;
                            break 'match_loop;
                        }
                        StpPolicy::CancelOldest => {
                            let removed = self.book.remove(maker_id).expect("maker exists");
                            self.release_order_reserve(
                                removed.account_id,
                                removed.side,
                                removed.price,
                                removed.remaining_qty,
                                removed.reserve_rate_bps,
                            );
                            let seq_id = self.next_seq();
                            report.events.push(EngineEvent::OrderCancelled {
                                seq_id,
                                order_id: removed.order_id,
                                account_id: removed.account_id,
                                remaining_qty: removed.remaining_qty,
                                reason: CancelReason::StpCancelOldest,
                                timestamp_ns: req.timestamp_ns,
                            });
                            curr_idx = next_idx;
                            continue;
                        }
                        StpPolicy::CancelBoth => {
                            let removed = self.book.remove(maker_id).expect("maker exists");
                            self.release_order_reserve(
                                removed.account_id,
                                removed.side,
                                removed.price,
                                removed.remaining_qty,
                                removed.reserve_rate_bps,
                            );
                            let seq_id = self.next_seq();
                            report.events.push(EngineEvent::OrderCancelled {
                                seq_id,
                                order_id: removed.order_id,
                                account_id: removed.account_id,
                                remaining_qty: removed.remaining_qty,
                                reason: CancelReason::StpCancelBoth,
                                timestamp_ns: req.timestamp_ns,
                            });
                            stp_cancelled_taker = true;
                            stp_cancel_reason = CancelReason::StpCancelBoth;
                            break 'match_loop;
                        }
                        StpPolicy::Allow => unreachable!(),
                    }
                }

                let fill_qty = remaining_qty.min(maker_rem);
                let buyer_reserve_used = match req.side {
                    Side::Bid => {
                        let reserve_price = match req.order_type {
                            OrderType::Limit => req.price,
                            OrderType::Market => best_price,
                        };
                        Ledger::compute_bid_reserve(reserve_price, fill_qty, taker_reserve_rate_bps)
                            .expect("validated reserve")
                    }
                    Side::Ask => Ledger::compute_bid_reserve(best_price, fill_qty, maker_reserve_bps)
                        .expect("validated maker reserve"),
                };

                let (maker_fee, taker_fee) = self
                    .ledger
                    .settle_trade(
                        maker_acct,
                        req.account_id,
                        req.side,
                        best_price,
                        fill_qty,
                        buyer_reserve_used,
                        self.fees.maker_fee_bps,
                        self.fees.taker_fee_bps,
                    )
                    .expect("settlement invariant failed");

                // Decrement maker in book
                self.book.reduce_order(maker_id, fill_qty);

                // Track taker reserve consumed
                match req.side {
                    Side::Bid => taker_reserved_cash_left -= buyer_reserve_used,
                    Side::Ask => taker_reserved_shares_left -= fill_qty,
                }

                remaining_qty -= fill_qty;
                report.filled_qty += fill_qty;
                report.notional_filled += (best_price as i128) * (fill_qty as i128);

                let seq_id = self.next_seq();
                let trade_id = self.next_trade_id();
                let fill = Fill {
                    seq_id,
                    trade_id,
                    price: best_price,
                    qty: fill_qty,
                    maker_order_id: maker_id,
                    taker_order_id: req.order_id,
                    maker_account_id: maker_acct,
                    taker_account_id: req.account_id,
                    taker_side: req.side,
                    maker_fee,
                    taker_fee,
                    timestamp_ns: req.timestamp_ns,
                };
                report.fills.push(fill);
                report.events.push(EngineEvent::TradeExecuted(fill));

                curr_idx = next_idx;
            }
        }

        // 5) Handle remaining quantity (rest vs cancel)
        if remaining_qty > 0 {
            let can_rest = req.order_type == OrderType::Limit
                && matches!(req.tif, TimeInForce::Gtc | TimeInForce::PostOnly)
                && !stp_cancelled_taker;

            if can_rest {
                self.book.insert_resting(
                    req.order_id,
                    req.account_id,
                    req.side,
                    req.price,
                    req.qty,
                    remaining_qty,
                    taker_reserve_rate_bps,
                    req.timestamp_ns,
                );
                report.resting_qty = remaining_qty;
            } else {
                // Release remaining reservation
                match req.side {
                    Side::Bid => {
                        self.ledger
                            .release_cash(req.account_id, taker_reserved_cash_left)
                            .expect("release taker cash");
                    }
                    Side::Ask => {
                        self.ledger
                            .release_shares(req.account_id, taker_reserved_shares_left)
                            .expect("release taker shares");
                    }
                }
                let reason = if stp_cancelled_taker {
                    stp_cancel_reason
                } else {
                    CancelReason::IocRemainder
                };
                let seq_id = self.next_seq();
                report.events.push(EngineEvent::OrderCancelled {
                    seq_id,
                    order_id: req.order_id,
                    account_id: req.account_id,
                    remaining_qty,
                    reason,
                    timestamp_ns: req.timestamp_ns,
                });
            }
        } else if req.order_type == OrderType::Market && req.side == Side::Bid {
            // Market Buy exact preview reservation must drain cleanly to 0
            debug_assert_eq!(taker_reserved_cash_left, 0);
            if taker_reserved_cash_left > 0 {
                self.ledger
                    .release_cash(req.account_id, taker_reserved_cash_left)
                    .expect("release residual market buy cash");
            }
        } else {
            debug_assert_eq!(taker_reserved_cash_left, 0);
            debug_assert_eq!(taker_reserved_shares_left, 0);
        }

        report
    }

    pub fn cancel_order(&mut self, req: CancelRequest) -> Result<EngineEvent, RejectReason> {
        if let Some(wal) = &mut self.wal {
            let _ = wal.append(&WalCommand::CancelOrder(req));
        }
        self.apply_cancel(req)
    }

    fn apply_cancel(&mut self, req: CancelRequest) -> Result<EngineEvent, RejectReason> {
        let node = self
            .book
            .get_order(req.order_id)
            .ok_or(RejectReason::UnknownOrder)?;
        if node.account_id != req.account_id {
            return Err(RejectReason::NotOrderOwner);
        }

        let removed = self.book.remove(req.order_id).expect("order exists");
        self.release_order_reserve(
            removed.account_id,
            removed.side,
            removed.price,
            removed.remaining_qty,
            removed.reserve_rate_bps,
        );
        let seq_id = self.next_seq();
        Ok(EngineEvent::OrderCancelled {
            seq_id,
            order_id: removed.order_id,
            account_id: removed.account_id,
            remaining_qty: removed.remaining_qty,
            reason: CancelReason::UserRequested,
            timestamp_ns: req.timestamp_ns,
        })
    }

    fn preview_match(&self, req: &OrderRequest) -> MatchPreview {
        let mut remaining = req.qty;
        let mut fillable_qty: Qty = 0;
        let mut buyer_reserve_cash: i128 = 0;
        let mut overflow = false;
        let rate_bps = self.fees.market_taker_reserve_rate_bps();

        self.book.visit_opposing_fifo(req.side, |maker| {
            if remaining == 0 {
                return false;
            }
            if req.order_type == OrderType::Limit {
                let crosses = match req.side {
                    Side::Bid => req.price >= maker.price,
                    Side::Ask => req.price <= maker.price,
                };
                if !crosses {
                    return false;
                }
            }
            if maker.account_id == req.account_id && req.stp != StpPolicy::Allow {
                return match req.stp {
                    StpPolicy::CancelOldest => true,
                    StpPolicy::CancelNewest | StpPolicy::CancelBoth => false,
                    StpPolicy::Allow => unreachable!(),
                };
            }

            let take = remaining.min(maker.remaining_qty);
            if req.order_type == OrderType::Market && req.side == Side::Bid {
                match Ledger::compute_bid_reserve(maker.price, take, rate_bps) {
                    Ok(cost) => match buyer_reserve_cash.checked_add(cost) {
                        Some(sum) => buyer_reserve_cash = sum,
                        None => {
                            overflow = true;
                            return false;
                        }
                    },
                    Err(_) => {
                        overflow = true;
                        return false;
                    }
                }
            }
            fillable_qty += take;
            remaining -= take;
            remaining > 0
        });

        MatchPreview {
            fillable_qty,
            buyer_reserve_cash,
            overflow,
        }
    }

    fn release_order_reserve(
        &mut self,
        account_id: AccountId,
        side: Side,
        price: PriceTick,
        remaining_qty: Qty,
        reserve_rate_bps: i64,
    ) {
        match side {
            Side::Bid => {
                let amt = Ledger::compute_bid_reserve(price, remaining_qty, reserve_rate_bps)
                    .expect("valid stored reserve");
                self.ledger
                    .release_cash(account_id, amt)
                    .expect("release resting bid cash");
            }
            Side::Ask => {
                self.ledger
                    .release_shares(account_id, remaining_qty)
                    .expect("release resting ask shares");
            }
        }
    }

    fn reject(
        &mut self,
        req: OrderRequest,
        reason: RejectReason,
        mut report: OrderReport,
    ) -> OrderReport {
        let seq_id = self.next_seq();
        report.accepted = false;
        report.reject_reason = Some(reason);
        report.events.push(EngineEvent::OrderRejected {
            seq_id,
            order_id: req.order_id,
            account_id: req.account_id,
            reason,
            timestamp_ns: req.timestamp_ns,
        });
        report
    }

    pub fn replay_wal_file<P: AsRef<Path>>(path: P, fees: FeeSchedule) -> io::Result<Self> {
        let cmds = read_wal(path)?;
        let mut eng = Self::new(fees);
        for cmd in cmds {
            match cmd {
                WalCommand::CreateAccount {
                    account_id,
                    initial_cash,
                    initial_shares,
                } => {
                    eng.ledger
                        .create_account(account_id, initial_cash, initial_shares)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                }
                WalCommand::SubmitOrder(req) => {
                    eng.apply_submit(req);
                }
                WalCommand::CancelOrder(req) => {
                    let _ = eng.apply_cancel(req);
                }
            }
        }
        Ok(eng)
    }

    pub fn flush_wal(&mut self) -> io::Result<()> {
        if let Some(wal) = &mut self.wal {
            wal.sync_data()?;
        }
        Ok(())
    }

    #[inline]
    pub fn snapshot(&self, depth: usize) -> BookSnapshot {
        self.book.snapshot(depth)
    }

    #[inline]
    pub fn account_balance(&self, account_id: AccountId) -> Option<AccountBalance> {
        self.ledger.balance(account_id)
    }

    #[inline]
    pub fn queue_position(&self, order_id: OrderId) -> Option<(Qty, u32)> {
        self.book.queue_position(order_id)
    }

    #[inline]
    pub fn seq_id(&self) -> SeqId {
        self.seq_id
    }

    #[inline]
    pub fn trade_count(&self) -> u64 {
        self.trade_id
    }

    #[inline]
    pub fn resting_orders(&self) -> usize {
        self.book.len()
    }

    #[inline]
    pub fn exchange_fee_pool(&self) -> i128 {
        self.ledger.exchange_fee_pool()
    }

    #[inline]
    pub fn fees(&self) -> FeeSchedule {
        self.fees
    }

    #[inline]
    pub fn order_remaining_qty(&self, order_id: OrderId) -> Option<Qty> {
        self.book.get_order(order_id).map(|n| n.remaining_qty)
    }

    #[allow(clippy::type_complexity)]
    pub fn open_orders_for_account(
        &self,
        account_id: AccountId,
    ) -> Vec<(OrderId, Side, PriceTick, Qty, Qty, Qty, u32, TimestampNs)> {
        let mut out = Vec::new();
        self.book.for_each_resting(|node| {
            if node.account_id == account_id {
                let (ahead_qty, ahead_orders) =
                    self.book.queue_position(node.order_id).unwrap_or((0, 0));
                out.push((
                    node.order_id,
                    node.side,
                    node.price,
                    node.initial_qty,
                    node.remaining_qty,
                    ahead_qty,
                    ahead_orders,
                    node.timestamp_ns,
                ));
            }
        });
        out
    }

    pub fn cancel_all_for_account(
        &mut self,
        account_id: AccountId,
        timestamp_ns: TimestampNs,
    ) -> Vec<EngineEvent> {
        let mut ids = Vec::new();
        self.book.for_each_resting(|node| {
            if node.account_id == account_id {
                ids.push(node.order_id);
            }
        });
        let mut events = Vec::with_capacity(ids.len());
        for order_id in ids {
            if let Ok(ev) = self.cancel_order(CancelRequest {
                order_id,
                account_id,
                timestamp_ns,
            }) {
                events.push(ev);
            }
        }
        events
    }

    /// Full cross-subsystem invariant verification:
    /// 1. OrderBook FIFO links, slab integrity, no crossed book
    /// 2. Double-entry Ledger zero-sum conservation & non-negative balances
    /// 3. Exact per-account match between resting orders and reserved cash/shares
    pub fn verify_invariants(&self) -> Result<(), String> {
        self.book.verify_invariants()?;
        self.ledger.verify_invariants()?;

        let mut expected_cash: BTreeMap<AccountId, i128> = BTreeMap::new();
        let mut expected_shares: BTreeMap<AccountId, Qty> = BTreeMap::new();

        let mut err: Option<String> = None;
        self.book.for_each_resting(|node| {
            if err.is_some() {
                return;
            }
            match node.side {
                Side::Bid => {
                    match Ledger::compute_bid_reserve(
                        node.price,
                        node.remaining_qty,
                        node.reserve_rate_bps,
                    ) {
                        Ok(amt) => {
                            *expected_cash.entry(node.account_id).or_insert(0) += amt;
                        }
                        Err(e) => err = Some(format!("reserve overflow on resting bid: {e:?}")),
                    }
                }
                Side::Ask => {
                    *expected_shares.entry(node.account_id).or_insert(0) += node.remaining_qty;
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }

        for (&id, bal) in self.ledger.accounts() {
            let exp_c = expected_cash.get(&id).copied().unwrap_or(0);
            let exp_s = expected_shares.get(&id).copied().unwrap_or(0);
            if bal.reserved_cash != exp_c {
                return Err(format!(
                    "account {id} reserved_cash mismatch: ledger={} vs book={exp_c}",
                    bal.reserved_cash
                ));
            }
            if bal.reserved_shares != exp_s {
                return Err(format!(
                    "account {id} reserved_shares mismatch: ledger={} vs book={exp_s}",
                    bal.reserved_shares
                ));
            }
        }
        Ok(())
    }

    /// Deterministic FNV-1a 64-bit hash over engine state (accounts, fees, resting FIFO book).
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };

        mix(&mut h, &self.seq_id.to_le_bytes());
        mix(&mut h, &self.trade_id.to_le_bytes());
        mix(&mut h, &self.ledger.exchange_fee_pool().to_le_bytes());

        for (&id, bal) in self.ledger.accounts() {
            mix(&mut h, &id.to_le_bytes());
            mix(&mut h, &bal.free_cash.to_le_bytes());
            mix(&mut h, &bal.reserved_cash.to_le_bytes());
            mix(&mut h, &bal.free_shares.to_le_bytes());
            mix(&mut h, &bal.reserved_shares.to_le_bytes());
        }

        self.book.for_each_resting(|n| {
            mix(&mut h, &n.order_id.to_le_bytes());
            mix(&mut h, &n.account_id.to_le_bytes());
            mix(&mut h, &[n.side as u8]);
            mix(&mut h, &n.price.to_le_bytes());
            mix(&mut h, &n.remaining_qty.to_le_bytes());
            mix(&mut h, &n.reserve_rate_bps.to_le_bytes());
        });

        h
    }
}

pub fn price_tick_to_str(price: PriceTick) -> String {
    let whole = price / 100;
    let frac = (price % 100).abs();
    format!("{whole}.{frac:02}")
}