use proptest::prelude::*;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use quant_engine::engine::MatchingEngine;
use quant_engine::types::{
    dollars_to_cash, CancelRequest, FeeSchedule, OrderRequest, OrderType, Side, StpPolicy,
    TimeInForce,
};

#[derive(Clone, Debug)]
enum FuzzOp {
    Submit {
        account: u32,
        is_bid: bool,
        is_market: bool,
        tif_idx: u8,
        price: i64,
        qty: i64,
        stp_idx: u8,
    },
    Cancel {
        order_idx: usize,
        account_offset: u32,
    },
}

fn arb_op() -> impl Strategy<Value = FuzzOp> {
    prop_oneof![
        4 => (
            1u32..=5,
            any::<bool>(),
            prop::bool::weighted(0.15),
            0u8..4,
            9_990i64..=10_010,
            1i64..=25,
            0u8..4,
        ).prop_map(|(account, is_bid, is_market, tif_idx, price, qty, stp_idx)| FuzzOp::Submit {
            account,
            is_bid,
            is_market,
            tif_idx,
            price,
            qty,
            stp_idx,
        }),
        1 => (0usize..200, 0u32..2).prop_map(|(order_idx, account_offset)| FuzzOp::Cancel {
            order_idx,
            account_offset,
        }),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(80))]
    #[test]
    fn clob_invariants_and_wal_replay_always_hold(ops in prop::collection::vec(arb_op(), 50..250)) {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let wal_path = std::env::temp_dir().join(format!(
            "qe_fuzz_{}_{}.wal",
            std::process::id(),
            nanos
        ));
        let fees = FeeSchedule::new(-1, 3).unwrap();
        let cash = dollars_to_cash(1_000_000).unwrap();

        let (live_hash, replayed_hash) = {
            let mut eng = MatchingEngine::with_wal(fees, &wal_path).unwrap();
            for a in 1u32..=5 {
                eng.create_account(a, cash, 10_000).unwrap();
            }

            let mut next_oid: u64 = 1;
            let mut resting_ids: Vec<(u64, u32)> = Vec::new();

            for (step, op) in ops.iter().enumerate() {
                match *op {
                    FuzzOp::Submit { account, is_bid, is_market, tif_idx, price, qty, stp_idx } => {
                        let oid = next_oid;
                        next_oid += 1;
                        let side = if is_bid { Side::Bid } else { Side::Ask };
                        let order_type = if is_market { OrderType::Market } else { OrderType::Limit };
                        let tif = TimeInForce::from_u8(tif_idx).unwrap();
                        let stp = StpPolicy::from_u8(stp_idx).unwrap();
                        let rep = eng.submit_order(OrderRequest {
                            order_id: oid,
                            account_id: account,
                            side,
                            order_type,
                            tif,
                            price: if is_market { 0 } else { price },
                            qty,
                            stp,
                            timestamp_ns: step as u64,
                        });
                        if rep.resting_qty > 0 {
                            resting_ids.push((oid, account));
                        }
                    }
                    FuzzOp::Cancel { order_idx, account_offset } => {
                        if !resting_ids.is_empty() {
                            let (oid, owner) = resting_ids[order_idx % resting_ids.len()];
                            let caller = if account_offset == 0 { owner } else { ((owner) % 5) + 1 };
                            let _ = eng.cancel_order(CancelRequest {
                                order_id: oid,
                                account_id: caller,
                                timestamp_ns: step as u64,
                            });
                        }
                    }
                }
                eng.verify_invariants().expect("invariant violated mid-stream");
            }

            eng.flush_wal().unwrap();
            let h1 = eng.state_hash();
            drop(eng);

            let replayed = MatchingEngine::replay_wal_file(&wal_path, fees).unwrap();
            replayed.verify_invariants().expect("replayed invariant violated");
            let h2 = replayed.state_hash();
            (h1, h2)
        };

        let _ = fs::remove_file(&wal_path);
        prop_assert_eq!(live_hash, replayed_hash);
    }
}