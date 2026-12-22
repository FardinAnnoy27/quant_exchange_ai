use std::time::Instant;

use quant_engine::engine::MatchingEngine;
use quant_engine::types::{
    dollars_to_cash, CancelRequest, FeeSchedule, OrderRequest, OrderType, Side, StpPolicy,
    TimeInForce,
};

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, max: u64) -> u64 {
        self.next() % max
    }
}

fn pct(sorted_ns: &[u64], p: f64) -> f64 {
    let idx = ((sorted_ns.len() - 1) as f64 * p).round() as usize;
    sorted_ns[idx] as f64 / 1000.0
}

fn main() {
    const N_ACCOUNTS: u32 = 16;
    const N_WARMUP: usize = 20_000;
    const N_OPS: usize = 200_000;

    let fees = FeeSchedule::new(-1, 3).expect("valid fees");
    let mut eng = MatchingEngine::new(fees);
    let cash = dollars_to_cash(10_000_000).unwrap();
    for acct in 0..N_ACCOUNTS {
        eng.create_account(acct, cash, 1_000_000).unwrap();
    }

    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let mut live_orders: Vec<(u64, u32)> = Vec::with_capacity(4096);
    let mut next_oid: u64 = 1;
    let mut mid: i64 = 10_000; // $100.00

    let mut run_op = |eng: &mut MatchingEngine, rng: &mut XorShift64, i: u64| {
        let r = rng.range(100);
        if r < 22 && !live_orders.is_empty() {
            let pick = rng.range(live_orders.len() as u64) as usize;
            let (oid, acct) = live_orders.swap_remove(pick);
            let _ = eng.cancel_order(CancelRequest {
                order_id: oid,
                account_id: acct,
                timestamp_ns: i,
            });
            return;
        }

        if r % 19 == 0 {
            mid += (rng.range(5) as i64) - 2;
            mid = mid.clamp(9_500, 10_500);
        }

        let side = if rng.range(2) == 0 {
            Side::Bid
        } else {
            Side::Ask
        };
        let acct = rng.range(N_ACCOUNTS as u64) as u32;
        let qty = (rng.range(20) + 1) as i64;
        let oid = next_oid;
        next_oid += 1;

        let (otype, tif, price) = match r {
            0..=59 => {
                let offset = (rng.range(11) as i64) - 5;
                (OrderType::Limit, TimeInForce::Gtc, mid + offset)
            }
            60..=79 => {
                let offset = if side == Side::Bid { -1 } else { 1 } * (rng.range(4) as i64 + 1);
                (OrderType::Limit, TimeInForce::PostOnly, mid + offset)
            }
            80..=91 => (OrderType::Limit, TimeInForce::Ioc, mid + if side == Side::Bid { 2 } else { -2 }),
            _ => (OrderType::Market, TimeInForce::Ioc, 0),
        };

        let rep = eng.submit_order(OrderRequest {
            order_id: oid,
            account_id: acct,
            side,
            order_type: otype,
            tif,
            price,
            qty,
            stp: StpPolicy::CancelOldest,
            timestamp_ns: i,
        });
        if rep.resting_qty > 0 && live_orders.len() < 4000 {
            live_orders.push((oid, acct));
        }
    };

    for i in 0..N_WARMUP as u64 {
        run_op(&mut eng, &mut rng, i);
    }

    let mut latencies_ns = Vec::with_capacity(N_OPS);
    let total_start = Instant::now();
    for i in 0..N_OPS as u64 {
        let t0 = Instant::now();
        run_op(&mut eng, &mut rng, N_WARMUP as u64 + i);
        latencies_ns.push(t0.elapsed().as_nanos() as u64);
    }
    let total_elapsed = total_start.elapsed();

    eng.verify_invariants().expect("invariant check failed!");
    latencies_ns.sort_unstable();

    let throughput = N_OPS as f64 / total_elapsed.as_secs_f64();
    println!("=== PHASE 1 RUST CLOB BENCHMARK ===");
    println!("Ops:          {} mixed (Limit/PostOnly/IOC/Market/Cancel)", N_OPS);
    println!("Elapsed:      {:.3} ms", total_elapsed.as_secs_f64() * 1000.0);
    println!("Throughput:   {:.0} ops/sec", throughput);
    println!("Trades:       {}", eng.trade_count());
    println!("Resting:      {}", eng.resting_orders());
    println!("Latency p50:  {:.3} us", pct(&latencies_ns, 0.50));
    println!("Latency p95:  {:.3} us", pct(&latencies_ns, 0.95));
    println!("Latency p99:  {:.3} us", pct(&latencies_ns, 0.99));
    println!("Latency p99.9:{:.3} us", pct(&latencies_ns, 0.999));
    println!("Invariants:   PASS");
    println!("State hash:   {:#018x}", eng.state_hash());
}