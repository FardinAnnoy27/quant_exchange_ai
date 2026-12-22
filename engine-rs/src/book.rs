use std::collections::{BTreeMap, HashMap};

use crate::types::{
    AccountId, BookSnapshot, OrderId, PriceLevelSnapshot, PriceTick, Qty, Side, TimestampNs,
};

pub const NONE: usize = usize::MAX;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct OrderNode {
    pub order_id: OrderId,
    pub account_id: AccountId,
    pub side: Side,
    pub price: PriceTick,
    pub initial_qty: Qty,
    pub remaining_qty: Qty,
    pub reserve_rate_bps: i64,
    pub timestamp_ns: TimestampNs,
    pub prev: usize,
    pub next: usize,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PriceLevel {
    pub head: usize,
    pub tail: usize,
    pub total_qty: i128,
    pub order_count: u32,
}

impl PriceLevel {
    fn new(idx: usize, qty: Qty) -> Self {
        Self {
            head: idx,
            tail: idx,
            total_qty: qty as i128,
            order_count: 1,
        }
    }
}

#[derive(Debug, Default)]
pub struct OrderBook {
    bids: BTreeMap<PriceTick, PriceLevel>,
    asks: BTreeMap<PriceTick, PriceLevel>,
    nodes: Vec<Option<OrderNode>>,
    free_slots: Vec<usize>,
    index: HashMap<OrderId, usize>,
}

impl OrderBook {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    pub fn contains(&self, order_id: OrderId) -> bool {
        self.index.contains_key(&order_id)
    }

    #[inline]
    pub fn best_bid(&self) -> Option<PriceTick> {
        self.bids.keys().next_back().copied()
    }

    #[inline]
    pub fn best_ask(&self) -> Option<PriceTick> {
        self.asks.keys().next().copied()
    }

    #[inline]
    pub fn best_price(&self, side: Side) -> Option<PriceTick> {
        match side {
            Side::Bid => self.best_bid(),
            Side::Ask => self.best_ask(),
        }
    }

    #[inline]
    pub fn is_crossed(&self) -> bool {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => b >= a,
            _ => false,
        }
    }

    #[inline]
    pub fn would_cross(&self, incoming_side: Side, price: PriceTick) -> bool {
        match incoming_side {
            Side::Bid => self.best_ask().is_some_and(|ask| price >= ask),
            Side::Ask => self.best_bid().is_some_and(|bid| price <= bid),
        }
    }

    #[inline]
    pub fn head_of_side(&self, side: Side) -> Option<(PriceTick, usize)> {
        match side {
            Side::Bid => self.bids.iter().next_back().map(|(&p, l)| (p, l.head)),
            Side::Ask => self.asks.iter().next().map(|(&p, l)| (p, l.head)),
        }
    }

    #[inline]
    pub fn node_at(&self, idx: usize) -> Option<&OrderNode> {
        self.nodes.get(idx).and_then(|o| o.as_ref())
    }

    #[inline]
    pub fn get_order(&self, order_id: OrderId) -> Option<&OrderNode> {
        let &idx = self.index.get(&order_id)?;
        self.node_at(idx)
    }

    /// Walks all opposing resting orders in strict Price-Time FIFO order until callback returns false.
    pub fn visit_opposing_fifo<F>(&self, incoming_side: Side, mut f: F)
    where
        F: FnMut(&OrderNode) -> bool,
    {
        match incoming_side {
            Side::Bid => {
                for level in self.asks.values() {
                    let mut curr = level.head;
                    while curr != NONE {
                        let node = self.nodes[curr].as_ref().expect("valid node");
                        if !f(node) {
                            return;
                        }
                        curr = node.next;
                    }
                }
            }
            Side::Ask => {
                for level in self.bids.values().rev() {
                    let mut curr = level.head;
                    while curr != NONE {
                        let node = self.nodes[curr].as_ref().expect("valid node");
                        if !f(node) {
                            return;
                        }
                        curr = node.next;
                    }
                }
            }
        }
    }

    pub fn insert_resting(
        &mut self,
        order_id: OrderId,
        account_id: AccountId,
        side: Side,
        price: PriceTick,
        initial_qty: Qty,
        remaining_qty: Qty,
        reserve_rate_bps: i64,
        timestamp_ns: TimestampNs,
    ) {
        debug_assert!(!self.index.contains_key(&order_id));
        debug_assert!(price > 0 && remaining_qty > 0);

        let idx = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(None);
            slot
        };

        let map = match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };

        let prev = if let Some(level) = map.get_mut(&price) {
            let old_tail = level.tail;
            self.nodes[old_tail].as_mut().expect("tail node exists").next = idx;
            level.tail = idx;
            level.total_qty += remaining_qty as i128;
            level.order_count += 1;
            old_tail
        } else {
            map.insert(price, PriceLevel::new(idx, remaining_qty));
            NONE
        };

        self.nodes[idx] = Some(OrderNode {
            order_id,
            account_id,
            side,
            price,
            initial_qty,
            remaining_qty,
            reserve_rate_bps,
            timestamp_ns,
            prev,
            next: NONE,
        });
        self.index.insert(order_id, idx);
    }

    /// Decrements remaining_qty of a resting node. Removes it automatically if filled to zero.
    /// Returns the updated node snapshot (remaining_qty == 0 if removed).
    pub fn reduce_order(&mut self, order_id: OrderId, fill_qty: Qty) -> OrderNode {
        let idx = *self.index.get(&order_id).expect("order exists");
        let (side, price, rem_after) = {
            let node = self.nodes[idx].as_ref().expect("node exists");
            debug_assert!(fill_qty > 0 && fill_qty <= node.remaining_qty);
            (node.side, node.price, node.remaining_qty - fill_qty)
        };

        if rem_after == 0 {
            let mut removed = self.remove_index(idx);
            removed.remaining_qty = 0;
            removed
        } else {
            let node = self.nodes[idx].as_mut().expect("node exists");
            node.remaining_qty = rem_after;
            let updated = *node;
            let map = match side {
                Side::Bid => &mut self.bids,
                Side::Ask => &mut self.asks,
            };
            let level = map.get_mut(&price).expect("level exists");
            level.total_qty -= fill_qty as i128;
            updated
        }
    }

    pub fn remove(&mut self, order_id: OrderId) -> Option<OrderNode> {
        let &idx = self.index.get(&order_id)?;
        Some(self.remove_index(idx))
    }

    fn remove_index(&mut self, idx: usize) -> OrderNode {
        let node = self.nodes[idx].take().expect("active node exists");
        self.index.remove(&node.order_id);

        let map = match node.side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        };
        let empty = {
            let level = map.get_mut(&node.price).expect("price level exists");
            if node.prev != NONE {
                self.nodes[node.prev].as_mut().expect("prev exists").next = node.next;
            } else {
                level.head = node.next;
            }
            if node.next != NONE {
                self.nodes[node.next].as_mut().expect("next exists").prev = node.prev;
            } else {
                level.tail = node.prev;
            }
            level.total_qty -= node.remaining_qty as i128;
            level.order_count -= 1;
            level.order_count == 0
        };

        if empty {
            map.remove(&node.price);
        }

        self.free_slots.push(idx);
        node
    }

    /// Returns exact FIFO queue position ahead of this resting order: (ahead_qty, ahead_orders).
    pub fn queue_position(&self, order_id: OrderId) -> Option<(Qty, u32)> {
        let &idx = self.index.get(&order_id)?;
        let node = self.nodes[idx].as_ref()?;
        let mut curr = node.prev;
        let mut ahead_qty: i128 = 0;
        let mut ahead_orders: u32 = 0;
        while curr != NONE {
            let p = self.nodes[curr].as_ref()?;
            ahead_qty += p.remaining_qty as i128;
            ahead_orders += 1;
            curr = p.prev;
        }
        Some((ahead_qty.min(i64::MAX as i128) as Qty, ahead_orders))
    }

    pub fn snapshot(&self, depth: usize) -> BookSnapshot {
        let best_bid = self.best_bid();
        let best_ask = self.best_ask();
        let spread = match (best_bid, best_ask) {
            (Some(b), Some(a)) => Some(a - b),
            _ => None,
        };

        let bids = self
            .bids
            .iter()
            .rev()
            .take(depth)
            .map(|(&price, l)| PriceLevelSnapshot {
                price,
                qty: l.total_qty,
                order_count: l.order_count,
            })
            .collect();

        let asks = self
            .asks
            .iter()
            .take(depth)
            .map(|(&price, l)| PriceLevelSnapshot {
                price,
                qty: l.total_qty,
                order_count: l.order_count,
            })
            .collect();

        BookSnapshot {
            best_bid,
            best_ask,
            spread,
            bids,
            asks,
        }
    }

    /// Iterates every resting node in deterministic Price-Time FIFO order (Bids desc, then Asks asc).
    pub fn for_each_resting<F>(&self, mut f: F)
    where
        F: FnMut(&OrderNode),
    {
        for level in self.bids.values().rev() {
            let mut curr = level.head;
            while curr != NONE {
                let node = self.nodes[curr].as_ref().expect("valid node");
                f(node);
                curr = node.next;
            }
        }
        for level in self.asks.values() {
            let mut curr = level.head;
            while curr != NONE {
                let node = self.nodes[curr].as_ref().expect("valid node");
                f(node);
                curr = node.next;
            }
        }
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        if self.is_crossed() {
            return Err(format!(
                "crossed book: best_bid={:?}, best_ask={:?}",
                self.best_bid(),
                self.best_ask()
            ));
        }

        let mut free_seen = vec![false; self.nodes.len()];
        for &slot in &self.free_slots {
            if slot >= self.nodes.len() {
                return Err(format!("free slot out of bounds: {slot}"));
            }
            if free_seen[slot] {
                return Err(format!("duplicate free slot: {slot}"));
            }
            if self.nodes[slot].is_some() {
                return Err(format!("free slot points to live node: {slot}"));
            }
            free_seen[slot] = true;
        }

        let mut visited_count: usize = 0;

        for (side, map) in [(Side::Bid, &self.bids), (Side::Ask, &self.asks)] {
            for (&price, level) in map {
                if price <= 0 {
                    return Err(format!("non-positive price level: {price}"));
                }
                if level.order_count == 0 || level.head == NONE || level.tail == NONE {
                    return Err(format!("empty price level retained at {price}"));
                }

                let mut curr = level.head;
                let mut prev = NONE;
                let mut qty_sum: i128 = 0;
                let mut count: u32 = 0;

                while curr != NONE {
                    if curr >= self.nodes.len() || free_seen[curr] {
                        return Err(format!("corrupt node index {curr} at level {price}"));
                    }
                    let node = self.nodes[curr]
                        .as_ref()
                        .ok_or_else(|| format!("missing node {curr} at level {price}"))?;
                    if node.side != side || node.price != price {
                        return Err(format!("node {curr} side/price mismatch at level {price}"));
                    }
                    if node.remaining_qty <= 0 || node.remaining_qty > node.initial_qty {
                        return Err(format!("invalid remaining_qty on order {}", node.order_id));
                    }
                    if node.prev != prev {
                        return Err(format!("broken prev pointer on order {}", node.order_id));
                    }
                    if self.index.get(&node.order_id) != Some(&curr) {
                        return Err(format!("index mismatch for order {}", node.order_id));
                    }
                    qty_sum += node.remaining_qty as i128;
                    count += 1;
                    visited_count += 1;
                    prev = curr;
                    curr = node.next;
                }

                if prev != level.tail {
                    return Err(format!("tail mismatch at price {price}"));
                }
                if count != level.order_count {
                    return Err(format!(
                        "order_count mismatch at {price}: {} vs {}",
                        count, level.order_count
                    ));
                }
                if qty_sum != level.total_qty {
                    return Err(format!(
                        "total_qty mismatch at {price}: {} vs {}",
                        qty_sum, level.total_qty
                    ));
                }
            }
        }

        if visited_count != self.index.len() {
            return Err(format!(
                "index size mismatch: visited {visited_count}, index {}",
                self.index.len()
            ));
        }

        let live_slots = self.nodes.len() - self.free_slots.len();
        if live_slots != visited_count {
            return Err(format!(
                "slab slot leak: live {live_slots}, visited {visited_count}"
            ));
        }

        Ok(())
    }
}