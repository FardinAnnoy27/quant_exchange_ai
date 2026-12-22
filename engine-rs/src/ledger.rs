use std::collections::BTreeMap;

use crate::types::{AccountId, PriceTick, Qty, RejectReason, Side, CASH_SCALE};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AccountBalance {
    pub free_cash: i128,
    pub reserved_cash: i128,
    pub free_shares: Qty,
    pub reserved_shares: Qty,
}

#[derive(Debug, Default)]
pub struct Ledger {
    accounts: BTreeMap<AccountId, AccountBalance>,
    initial_total_cash: i128,
    initial_total_shares: i128,
    exchange_fee_pool: i128,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn create_account(
        &mut self,
        account_id: AccountId,
        initial_cash: i128,
        initial_shares: Qty,
    ) -> Result<(), String> {
        if self.accounts.contains_key(&account_id) {
            return Err(format!("account {account_id} already exists"));
        }
        if initial_cash < 0 {
            return Err("initial_cash cannot be negative".to_string());
        }
        if initial_shares < 0 {
            return Err("initial_shares cannot be negative".to_string());
        }

        let new_total_cash = self
            .initial_total_cash
            .checked_add(initial_cash)
            .ok_or_else(|| "initial_total_cash overflow".to_string())?;
        let new_total_shares = self
            .initial_total_shares
            .checked_add(initial_shares as i128)
            .ok_or_else(|| "initial_total_shares overflow".to_string())?;

        self.accounts.insert(
            account_id,
            AccountBalance {
                free_cash: initial_cash,
                reserved_cash: 0,
                free_shares: initial_shares,
                reserved_shares: 0,
            },
        );
        self.initial_total_cash = new_total_cash;
        self.initial_total_shares = new_total_shares;
        Ok(())
    }

    #[inline]
    pub fn has_account(&self, account_id: AccountId) -> bool {
        self.accounts.contains_key(&account_id)
    }

    #[inline]
    pub fn balance(&self, account_id: AccountId) -> Option<AccountBalance> {
        self.accounts.get(&account_id).copied()
    }

    #[inline]
    pub fn accounts(&self) -> &BTreeMap<AccountId, AccountBalance> {
        &self.accounts
    }

    #[inline]
    pub fn exchange_fee_pool(&self) -> i128 {
        self.exchange_fee_pool
    }

    #[inline]
    pub fn compute_bid_reserve(
        price: PriceTick,
        qty: Qty,
        reserve_rate_bps: i64,
    ) -> Result<i128, RejectReason> {
        let rate = CASH_SCALE
            .checked_add(reserve_rate_bps as i128)
            .ok_or(RejectReason::ArithmeticOverflow)?;
        (price as i128)
            .checked_mul(qty as i128)
            .and_then(|v| v.checked_mul(rate))
            .ok_or(RejectReason::ArithmeticOverflow)
    }

    pub fn reserve_cash(&mut self, account_id: AccountId, amount: i128) -> Result<(), RejectReason> {
        let acct = self
            .accounts
            .get_mut(&account_id)
            .ok_or(RejectReason::UnknownAccount)?;
        if amount < 0 {
            return Err(RejectReason::ArithmeticOverflow);
        }
        if acct.free_cash < amount {
            return Err(RejectReason::InsufficientFunds);
        }
        let next_reserved = acct
            .reserved_cash
            .checked_add(amount)
            .ok_or(RejectReason::ArithmeticOverflow)?;
        acct.free_cash -= amount;
        acct.reserved_cash = next_reserved;
        Ok(())
    }

    pub fn release_cash(&mut self, account_id: AccountId, amount: i128) -> Result<(), String> {
        let acct = self
            .accounts
            .get_mut(&account_id)
            .ok_or_else(|| format!("unknown account {account_id}"))?;
        if amount < 0 || acct.reserved_cash < amount {
            return Err(format!(
                "invalid cash release {amount} for account {account_id} (reserved={})",
                acct.reserved_cash
            ));
        }
        acct.reserved_cash -= amount;
        acct.free_cash += amount;
        Ok(())
    }

    pub fn reserve_shares(&mut self, account_id: AccountId, qty: Qty) -> Result<(), RejectReason> {
        let acct = self
            .accounts
            .get_mut(&account_id)
            .ok_or(RejectReason::UnknownAccount)?;
        if qty < 0 {
            return Err(RejectReason::InvalidQty);
        }
        if acct.free_shares < qty {
            return Err(RejectReason::InsufficientShares);
        }
        let next_reserved = acct
            .reserved_shares
            .checked_add(qty)
            .ok_or(RejectReason::ArithmeticOverflow)?;
        acct.free_shares -= qty;
        acct.reserved_shares = next_reserved;
        Ok(())
    }

    pub fn release_shares(&mut self, account_id: AccountId, qty: Qty) -> Result<(), String> {
        let acct = self
            .accounts
            .get_mut(&account_id)
            .ok_or_else(|| format!("unknown account {account_id}"))?;
        if qty < 0 || acct.reserved_shares < qty {
            return Err(format!(
                "invalid share release {qty} for account {account_id} (reserved={})",
                acct.reserved_shares
            ));
        }
        acct.reserved_shares -= qty;
        acct.free_shares += qty;
        Ok(())
    }

    /// Exact double-entry settlement for a single fill.
    /// Returns `(maker_fee, taker_fee)` in exact cash units.
    #[allow(clippy::too_many_arguments)]
    pub fn settle_trade(
        &mut self,
        maker_account_id: AccountId,
        taker_account_id: AccountId,
        taker_side: Side,
        fill_price: PriceTick,
        fill_qty: Qty,
        buyer_reserve_used: i128,
        maker_fee_bps: i64,
        taker_fee_bps: i64,
    ) -> Result<(i128, i128), String> {
        let notional_ticks = (fill_price as i128)
            .checked_mul(fill_qty as i128)
            .ok_or_else(|| "notional_ticks overflow".to_string())?;
        let notional_cash = notional_ticks
            .checked_mul(CASH_SCALE)
            .ok_or_else(|| "notional_cash overflow".to_string())?;
        let maker_fee = notional_ticks
            .checked_mul(maker_fee_bps as i128)
            .ok_or_else(|| "maker_fee overflow".to_string())?;
        let taker_fee = notional_ticks
            .checked_mul(taker_fee_bps as i128)
            .ok_or_else(|| "taker_fee overflow".to_string())?;

        let (buyer_id, seller_id, buyer_fee, seller_fee) = match taker_side {
            Side::Bid => (taker_account_id, maker_account_id, taker_fee, maker_fee),
            Side::Ask => (maker_account_id, taker_account_id, maker_fee, taker_fee),
        };

        let buyer_total_cost = notional_cash
            .checked_add(buyer_fee)
            .ok_or_else(|| "buyer_total_cost overflow".to_string())?;
        if buyer_reserve_used < buyer_total_cost {
            return Err(format!(
                "buyer reserve shortfall: reserved={buyer_reserve_used} < cost={buyer_total_cost}"
            ));
        }
        let buyer_refund = buyer_reserve_used - buyer_total_cost;
        let seller_proceeds = notional_cash
            .checked_sub(seller_fee)
            .ok_or_else(|| "seller_proceeds overflow".to_string())?;
        if seller_proceeds < 0 {
            return Err("negative seller proceeds".to_string());
        }

        // Update buyer
        {
            let buyer = self
                .accounts
                .get_mut(&buyer_id)
                .ok_or_else(|| format!("unknown buyer {buyer_id}"))?;
            if buyer.reserved_cash < buyer_reserve_used {
                return Err(format!("buyer {buyer_id} insufficient reserved cash"));
            }
            buyer.reserved_cash -= buyer_reserve_used;
            buyer.free_cash += buyer_refund;
            buyer.free_shares = buyer
                .free_shares
                .checked_add(fill_qty)
                .ok_or_else(|| "buyer free_shares overflow".to_string())?;
        }

        // Update seller
        {
            let seller = self
                .accounts
                .get_mut(&seller_id)
                .ok_or_else(|| format!("unknown seller {seller_id}"))?;
            if seller.reserved_shares < fill_qty {
                return Err(format!("seller {seller_id} insufficient reserved shares"));
            }
            seller.reserved_shares -= fill_qty;
            seller.free_cash = seller
                .free_cash
                .checked_add(seller_proceeds)
                .ok_or_else(|| "seller free_cash overflow".to_string())?;
        }

        self.exchange_fee_pool = self
            .exchange_fee_pool
            .checked_add(maker_fee)
            .and_then(|v| v.checked_add(taker_fee))
            .ok_or_else(|| "exchange_fee_pool overflow".to_string())?;

        Ok((maker_fee, taker_fee))
    }

    pub fn verify_invariants(&self) -> Result<(), String> {
        let mut cash_sum: i128 = 0;
        let mut share_sum: i128 = 0;

        for (&id, bal) in &self.accounts {
            if bal.free_cash < 0 || bal.reserved_cash < 0 {
                return Err(format!("negative cash balance on account {id}: {bal:?}"));
            }
            if bal.free_shares < 0 || bal.reserved_shares < 0 {
                return Err(format!("negative share balance on account {id}: {bal:?}"));
            }
            cash_sum = cash_sum
                .checked_add(bal.free_cash)
                .and_then(|v| v.checked_add(bal.reserved_cash))
                .ok_or_else(|| "cash_sum overflow".to_string())?;
            share_sum = share_sum
                .checked_add(bal.free_shares as i128)
                .and_then(|v| v.checked_add(bal.reserved_shares as i128))
                .ok_or_else(|| "share_sum overflow".to_string())?;
        }

        let conserved_cash = cash_sum
            .checked_add(self.exchange_fee_pool)
            .ok_or_else(|| "conserved_cash overflow".to_string())?;
        if conserved_cash != self.initial_total_cash {
            return Err(format!(
                "cash conservation violated: current={} vs initial={}",
                conserved_cash, self.initial_total_cash
            ));
        }
        if share_sum != self.initial_total_shares {
            return Err(format!(
                "share conservation violated: current={} vs initial={}",
                share_sum, self.initial_total_shares
            ));
        }
        Ok(())
    }
}