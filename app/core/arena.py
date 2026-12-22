from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import quant_engine

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.bots.registry import BOT_TIERS, create_bot
from app.core.config import (
    BOT_ACCOUNT_ID,
    BOT_INITIAL_CASH,
    BOT_INITIAL_SHARES,
    BOT_MAX_DRAWDOWN,
    BOT_MAX_ORDER_QTY,
    BOT_MAX_POSITION,
    INITIAL_MID_TICKS,
    MAKER_FEE_BPS,
    TAKER_FEE_BPS,
)

SCENARIOS: Dict[str, List[Tuple[int, str]]] = {
    "all": [
        (7101, "normal"), (7102, "toxic"), (7103, "flash_crash"), (7104, "high_latency"),
        (7105, "normal"), (7106, "toxic"), (7107, "flash_crash"), (7108, "high_latency"),
    ],
    "normal": [(7201, "normal"), (7202, "normal")],
    "toxic": [(7301, "toxic"), (7302, "toxic")],
    "flash_crash": [(7401, "flash_crash"), (7402, "flash_crash")],
    "high_latency": [(7501, "high_latency"), (7502, "high_latency")],
}


def _schedule_scenario_chaos(sim: quant_engine.MarketSimulator, regime: str, step_idx: int, seed: int) -> None:
    if regime == "normal":
        if step_idx in (160, 320):
            sim.inject_whale_sweep(side="bid" if (seed + step_idx) % 2 == 0 else "ask", qty=200)
    elif regime == "toxic":
        if step_idx == 80:
            sim.inject_toxic_flow(side="ask", duration_ms=2_800, intensity=5)
        elif step_idx == 210:
            sim.inject_toxic_flow(side="bid", duration_ms=2_800, intensity=5)
        elif step_idx == 340:
            sim.inject_whale_sweep(side="ask", qty=360)
    elif regime == "flash_crash":
        if step_idx == 120:
            sim.inject_flash_crash(drop_ticks=85, sweep_qty=480)
        elif step_idx == 280:
            sim.inject_spread_shock(extra_spread_ticks=10, duration_ms=2_000)
    elif regime == "high_latency":
        if step_idx == 60:
            sim.inject_latency_spike(extra_ms=120, duration_ms=3_800)
        elif step_idx == 200:
            sim.inject_toxic_flow(side="ask", duration_ms=2_000, intensity=4)
            sim.inject_spread_shock(extra_spread_ticks=8, duration_ms=2_000)


def _run_single_episode(
    tier: str,
    seed: int,
    regime: str,
    duration_ms: int,
    model_path: Optional[str | Path],
) -> Dict[str, object]:
    step_ms = 50
    n_steps = max(20, duration_ms // step_ms)
    sim = quant_engine.MarketSimulator(
        seed=seed,
        maker_fee_bps=MAKER_FEE_BPS,
        taker_fee_bps=TAKER_FEE_BPS,
        initial_mid_ticks=INITIAL_MID_TICKS,
    )
    sim.register_bot(
        account_id=BOT_ACCOUNT_ID,
        initial_cash_dollars=BOT_INITIAL_CASH,
        initial_shares=BOT_INITIAL_SHARES,
        submit_latency_ms=15,
        cancel_latency_ms=10,
        market_data_delay_ms=10,
        jitter_ms=0,
        max_order_qty=BOT_MAX_ORDER_QTY,
        max_position_abs=BOT_MAX_POSITION,
        max_price_collar_bps=600,
        max_orders_per_sec=60,
        max_drawdown_dollars=BOT_MAX_DRAWDOWN,
        max_stale_feed_ms=5_000,
    )
    bot = create_bot(tier, model_path=model_path)

    mid_series: Dict[int, float] = {}
    seen_bot_fills = set()
    bot_fill_records: List[Tuple[int, float, int]] = []  # (ts_ns, fill_price_ticks, sign: +1 buy / -1 sell)
    pnl_curve: List[float] = [0.0]
    pos_curve: List[int] = [0]

    for i in range(n_steps):
        _schedule_scenario_chaos(sim, regime, i, seed)
        sim.step(step_ms)
        hud = sim.hud_snapshot(bot_id=BOT_ACCOUNT_ID, depth=12, tape_limit=90, candle_limit=1, history_limit=1)
        bot.on_step(sim, hud)

        now_ns = int(hud["now_ns"])
        mid_series[now_ns] = float(hud["mid_price"])
        bs = hud["bot_stats"]
        pnl_curve.append(float(bs["net_pnl_dollars"]))
        pos_curve.append(int(bs["position"]))

        for t in hud["tape"]:
            if not t.get("is_bot_fill"):
                continue
            tid = int(t["trade_id"])
            if tid in seen_bot_fills:
                continue
            seen_bot_fills.add(tid)
            role = str(t.get("bot_role") or "")
            ts_side = str(t["taker_side"])
            bot_bought = (ts_side == "ask") if role == "MAKER" else (ts_side == "bid")
            bot_fill_records.append((int(t["timestamp_ns"]), float(t["price"]), 1 if bot_bought else -1))

    sim.verify_invariants()
    final_hud = sim.hud_snapshot(bot_id=BOT_ACCOUNT_ID, depth=5, tape_limit=5, candle_limit=1, history_limit=1)
    bs = final_hud["bot_stats"]

    # Exact PnL decomposition: negative net_fees_dollars means rebate earned!
    net_pnl = float(bs["net_pnl_dollars"])
    net_fees = float(bs["net_fees_dollars"])
    ex_rebate_pnl = net_pnl + net_fees

    # Peak-to-trough max drawdown ($)
    peak = -1e18
    max_dd = 0.0
    for v in pnl_curve:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > max_dd:
            max_dd = dd

    # 500ms adverse selection markout (ticks) using recorded mid series
    ts_sorted = sorted(mid_series.keys())
    ts_arr = np.array(ts_sorted, dtype=np.int64)
    mid_arr = np.array([mid_series[k] for k in ts_sorted], dtype=np.float64)
    markouts: List[float] = []
    horizon_ns = 500_000_000
    for f_ts, f_px, sign in bot_fill_records:
        idx = int(np.searchsorted(ts_arr, f_ts + horizon_ns, side="left"))
        if idx < len(ts_arr):
            markouts.append(sign * (mid_arr[idx] - f_px))

    avg_markout = float(np.mean(markouts)) if markouts else 0.0
    inv_rms = float(math.sqrt(np.mean(np.square(pos_curve))))
    max_inv = int(np.max(np.abs(pos_curve)))

    # 1-second return Sharpe ratio proxy (scaled by sqrt(252) only as intra-session ratio -> report raw step Sharpe!)
    pnl_1s = pnl_curve[::20]
    rets = np.diff(pnl_1s) if len(pnl_1s) >= 3 else np.array([0.0])
    std = float(np.std(rets))
    sharpe = float(np.mean(rets) / std) if std > 1e-6 else 0.0

    total_fills = int(bs["total_fills"])
    maker_pct = (100.0 * int(bs["maker_fills"]) / total_fills) if total_fills > 0 else 0.0

    return {
        "regime": regime,
        "seed": seed,
        "net_pnl": net_pnl,
        "ex_rebate_pnl": ex_rebate_pnl,
        "net_fees": net_fees,
        "max_dd": max_dd,
        "inv_rms": inv_rms,
        "max_inv": max_inv,
        "fills": total_fills,
        "maker_pct": maker_pct,
        "markout_500ms": avg_markout,
        "sharpe_1s": sharpe,
        "risk_halted": str(bs["risk_status"]) == "HALT",
        "pnl_curve": pnl_curve,
    }


def run_arena(
    scenario: str = "all",
    duration_ms: int = 20_000,
    model_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    episodes = SCENARIOS.get(scenario, SCENARIOS["all"])
    results: Dict[str, Dict[str, object]] = {}

    for tier, label in BOT_TIERS:
        ep_runs = [
            _run_single_episode(tier, seed, regime, duration_ms, model_path)
            for seed, regime in episodes
        ]
        # Aggregate KPIs cleanly across episodes
        avg_curve = np.mean(np.array([r["pnl_curve"] for r in ep_runs]), axis=0).tolist()
        results[tier] = {
            "tier": tier,
            "label": label,
            "net_pnl": float(sum(r["net_pnl"] for r in ep_runs)),
            "ex_rebate_pnl": float(sum(r["ex_rebate_pnl"] for r in ep_runs)),
            "net_fees": float(sum(r["net_fees"] for r in ep_runs)),
            "max_dd": float(max(r["max_dd"] for r in ep_runs)),
            "inv_rms": float(np.mean([r["inv_rms"] for r in ep_runs])),
            "max_inv": int(max(r["max_inv"] for r in ep_runs)),
            "fills": int(sum(r["fills"] for r in ep_runs)),
            "maker_pct": float(np.mean([r["maker_pct"] for r in ep_runs])),
            "markout_500ms": float(np.mean([r["markout_500ms"] for r in ep_runs])),
            "sharpe_1s": float(np.mean([r["sharpe_1s"] for r in ep_runs])),
            "halts": int(sum(1 for r in ep_runs if r["risk_halted"])),
            "avg_pnl_curve": avg_curve,
            "episodes": ep_runs,
        }

    return {
        "scenario": scenario,
        "duration_ms": duration_ms,
        "episode_count": len(episodes),
        "results": results,
    }


def _print_table(report: Dict[str, object]) -> None:
    print(
        f"\n=== A/B BOT ARENA ({report['scenario'].upper()}, "
        f"{report['episode_count']} identical-seed episodes x {report['duration_ms'] // 1000}s) ==="
    )
    header = (
        f"{'BOT':<12} {'NET PnL':>10} {'EX-REBATE':>10} {'FEES':>9} "
        f"{'MAX DD':>9} {'INV RMS':>8} {'FILLS':>7} {'MARKOUT(500ms)':>15} {'SHARPE(1s)':>11}"
    )
    print(header)
    print("-" * len(header))
    for tier, _ in BOT_TIERS:
        r = report["results"][tier]
        print(
            f"{r['label']:<12} {r['net_pnl']:>+10.2f} {r['ex_rebate_pnl']:>+10.2f} {r['net_fees']:>+9.2f} "
            f"{r['max_dd']:>9.2f} {r['inv_rms']:>8.1f} {r['fills']:>7d} {r['markout_500ms']:>+14.2f}t {r['sharpe_1s']:>+10.3f}"
        )


if __name__ == "__main__":
    rep = run_arena(scenario="all", duration_ms=20_000, model_path=ROOT / "models" / "obi_alpha.onnx")
    _print_table(rep)
    print("\n--- PER-REGIME BREAKDOWN (AVERAGE PER EPISODE) ---")
    for reg in ("normal", "toxic", "flash_crash", "high_latency"):
        print(f"\n[{reg.upper()}]")
        for tier, label in BOT_TIERS:
            eps = [e for e in rep["results"][tier]["episodes"] if e["regime"] == reg]
            if not eps:
                continue
            print(
                f"  {label:<12} NET={np.mean([e['net_pnl'] for e in eps]):>+8.2f} "
                f"EX-REB={np.mean([e['ex_rebate_pnl'] for e in eps]):>+8.2f} "
                f"DD={np.mean([e['max_dd'] for e in eps]):>6.2f} "
                f"INV_RMS={np.mean([e['inv_rms'] for e in eps]):>5.1f} "
                f"FILLS={np.mean([e['fills'] for e in eps]):>5.0f} "
                f"MKOUT={np.mean([e['markout_500ms'] for e in eps]):>+6.2f}t"
            )
    out = ROOT / "data" / "phase4_arena_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Strip heavy per-episode arrays before saving JSON summary
    clean = {
        "scenario": rep["scenario"],
        "episode_count": rep["episode_count"],
        "duration_ms": rep["duration_ms"],
        "results": {
            k: {mk: mv for mk, mv in v.items() if mk not in ("avg_pnl_curve", "episodes")}
            for k, v in rep["results"].items()
        },
    }
    out.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    print(f"\nSaved Arena summary -> {out}")