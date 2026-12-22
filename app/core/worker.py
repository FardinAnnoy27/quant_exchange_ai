from __future__ import annotations

import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Optional, Tuple

import quant_engine
from PyQt6.QtCore import QThread, pyqtSignal

from app.bots.registry import create_bot
from app.core.config import (
    BOT_ACCOUNT_ID,
    BOT_INITIAL_CASH,
    BOT_INITIAL_SHARES,
    BOT_MAX_DRAWDOWN,
    BOT_MAX_ORDER_QTY,
    BOT_MAX_POSITION,
    CRIMSON,
    EMERALD,
    GOLD_WARN,
    INITIAL_MID_TICKS,
    MAKER_FEE_BPS,
    SIM_SEED,
    TAKER_FEE_BPS,
)


class SimulationWorker(QThread):
    """Decoupled background simulation thread driving the Rust CLOB engine."""

    snapshot_ready = pyqtSignal()
    status_message = pyqtSignal(str, str)
    replay_count_changed = pyqtSignal(int)

    def __init__(
        self,
        wal_path: Optional[str] = None,
        seed: int = SIM_SEED,
        bot_tier: str = "onnx_ai",
        max_replay_frames: int = 600,
    ) -> None:
        super().__init__()
        self._seed = seed
        self._wal_path = wal_path
        self._bot_tier = bot_tier
        self._stop_event = threading.Event()
        self._cmd_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._lock = threading.Lock()

        self._running = True
        self._speed = 1.0
        self._latest_snapshot: Optional[dict] = None
        self._replay_buffer: Deque[dict] = deque(maxlen=max_replay_frames)
        self._last_replay_push_ns: int = -1

        self._sim = self._create_simulator(seed=self._seed)
        self._bot = create_bot(self._bot_tier, account_id=BOT_ACCOUNT_ID, order_qty=8, max_position=BOT_MAX_POSITION)
        self._sim.step(150)
        self._capture_snapshot(record_replay=True)

    def _create_simulator(self, seed: int) -> quant_engine.MarketSimulator:
        if self._wal_path:
            Path(self._wal_path).parent.mkdir(parents=True, exist_ok=True)
        sim = quant_engine.MarketSimulator(
            seed=seed,
            maker_fee_bps=MAKER_FEE_BPS,
            taker_fee_bps=TAKER_FEE_BPS,
            initial_mid_ticks=INITIAL_MID_TICKS,
            wal_path=self._wal_path,
        )
        sim.register_bot(
            account_id=BOT_ACCOUNT_ID,
            initial_cash_dollars=BOT_INITIAL_CASH,
            initial_shares=BOT_INITIAL_SHARES,
            submit_latency_ms=15,
            cancel_latency_ms=10,
            market_data_delay_ms=10,
            jitter_ms=2,
            max_order_qty=BOT_MAX_ORDER_QTY,
            max_position_abs=BOT_MAX_POSITION,
            max_price_collar_bps=600,
            max_orders_per_sec=60,
            max_drawdown_dollars=BOT_MAX_DRAWDOWN,
            max_stale_feed_ms=5_000,
        )
        return sim

    def _capture_snapshot(self, record_replay: bool = False) -> dict:
        snap = self._sim.hud_snapshot(
            bot_id=BOT_ACCOUNT_ID,
            depth=12,
            tape_limit=48,
            candle_limit=72,
            history_limit=220,
        )
        snap["strategy"] = dict(self._bot.last_telemetry)
        snap["bot_tier"] = self._bot_tier
        snap["sim_running"] = self._running
        snap["sim_speed"] = self._speed
        with self._lock:
            self._latest_snapshot = snap
            if record_replay and int(snap["now_ns"]) != self._last_replay_push_ns:
                self._replay_buffer.append(snap)
                self._last_replay_push_ns = int(snap["now_ns"])
                count = len(self._replay_buffer)
            else:
                count = -1
        if count >= 0:
            self.replay_count_changed.emit(count)
        return snap

    def latest_snapshot(self) -> Optional[dict]:
        with self._lock:
            return self._latest_snapshot

    def replay_frame(self, index: int) -> Optional[dict]:
        with self._lock:
            if not self._replay_buffer:
                return None
            clamped = max(0, min(len(self._replay_buffer) - 1, index))
            return self._replay_buffer[clamped]

    def replay_count(self) -> int:
        with self._lock:
            return len(self._replay_buffer)

    def send_command(self, name: str, payload: Any = None) -> None:
        self._cmd_queue.put((name, payload))

    def stop(self) -> None:
        self._stop_event.set()
        self.wait(2500)

    def _reset_session(self, message: str) -> None:
        self._sim = self._create_simulator(seed=self._seed)
        self._bot = create_bot(
            self._bot_tier,
            account_id=BOT_ACCOUNT_ID,
            order_qty=8,
            max_position=BOT_MAX_POSITION,
        )
        self._sim.step(150)
        with self._lock:
            self._replay_buffer.clear()
            self._last_replay_push_ns = -1
        self._capture_snapshot(record_replay=True)
        self.snapshot_ready.emit()
        self.status_message.emit(message, EMERALD)

    def _handle_command(self, name: str, payload: Any) -> None:
        if name == "set_running":
            self._running = bool(payload)
            self._capture_snapshot(record_replay=False)
            self.snapshot_ready.emit()
        elif name == "toggle_running":
            self._running = not self._running
            self._capture_snapshot(record_replay=False)
            self.snapshot_ready.emit()
        elif name == "set_speed":
            self._speed = max(0.25, min(20.0, float(payload)))
        elif name == "set_bot_tier":
            tier = str(payload)
            if tier != self._bot_tier:
                self._bot_tier = tier
                self._reset_session(f"Switched bot -> {tier.upper()} (clean seed reset)")
        elif name == "reset":
            self._reset_session("Simulator reset & WAL restarted")
        elif name == "flash_crash":
            self._sim.inject_flash_crash(drop_ticks=85, sweep_qty=480)
            self.status_message.emit("CHAOS: FLASH CRASH injected (-85 ticks + bid pull)", CRIMSON)
        elif name == "whale_buy":
            self._sim.inject_whale_sweep(side="bid", qty=420)
            self.status_message.emit("CHAOS: WHALE BUY sweep (420 lots)", EMERALD)
        elif name == "whale_sell":
            self._sim.inject_whale_sweep(side="ask", qty=420)
            self.status_message.emit("CHAOS: WHALE SELL sweep (420 lots)", CRIMSON)
        elif name == "toxic_flow":
            side = "ask" if payload == "ask" else "bid"
            self._sim.inject_toxic_flow(side=side, duration_ms=1800, intensity=4)
            lbl = "SELL" if side == "ask" else "BUY"
            self.status_message.emit(f"CHAOS: TOXIC {lbl} flow active (1.8s)", GOLD_WARN)
        elif name == "latency_spike":
            self._sim.inject_latency_spike(extra_ms=120, duration_ms=2500)
            self.status_message.emit("CHAOS: Wire LATENCY SPIKE +120ms (2.5s)", GOLD_WARN)
        elif name == "spread_shock":
            self._sim.inject_spread_shock(extra_spread_ticks=12, duration_ms=2200)
            self.status_message.emit("CHAOS: SPREAD SHOCK +12 ticks (2.2s)", GOLD_WARN)
        elif name == "kill_switch":
            n = self._sim.trigger_kill_switch(BOT_ACCOUNT_ID, "MANUAL_KILL_SWITCH")
            self._capture_snapshot(record_replay=True)
            self.snapshot_ready.emit()
            self.status_message.emit(
                f"KILL SWITCH: Halted bot & cancelled {n} resting orders", CRIMSON
            )
        elif name == "reset_halt":
            self._sim.reset_risk_halt(BOT_ACCOUNT_ID)
            self._capture_snapshot(record_replay=True)
            self.snapshot_ready.emit()
            self.status_message.emit("Risk Gate reset -> PASS", EMERALD)
        elif name == "verify_wal":
            self._verify_wal_parity()
        elif name == "step_once":
            dur = int(payload or 50)
            self._tick_sim(dur)

    def _verify_wal_parity(self) -> None:
        if not self._wal_path or not Path(self._wal_path).exists():
            self.status_message.emit("WAL verification unavailable (no WAL file)", GOLD_WARN)
            return
        try:
            self._sim.flush_wal()
            live_hash = self._sim.state_hash()
            t0 = time.perf_counter()
            replayed = quant_engine.MatchingEngine.replay_wal(
                self._wal_path,
                maker_fee_bps=MAKER_FEE_BPS,
                taker_fee_bps=TAKER_FEE_BPS,
            )
            replayed.verify_invariants()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rep_hash = replayed.state_hash()
            if rep_hash == live_hash:
                self.status_message.emit(
                    f"WAL REPLAY MATCH: {live_hash:#018x} ({dt_ms:.1f} ms)", EMERALD
                )
            else:
                self.status_message.emit(
                    f"WAL HASH MISMATCH: {rep_hash:#x} vs {live_hash:#x}", CRIMSON
                )
        except Exception as exc:
            self.status_message.emit(f"WAL VERIFY ERROR: {exc}", CRIMSON)

    def _tick_sim(self, duration_ms: int) -> None:
        self._sim.step(duration_ms)
        hud = self._sim.hud_snapshot(
            bot_id=BOT_ACCOUNT_ID,
            depth=12,
            tape_limit=64,
            candle_limit=72,
            history_limit=220,
        )
        self._bot.on_step(self._sim, hud)
        self._capture_snapshot(record_replay=True)
        self.snapshot_ready.emit()

    def run(self) -> None:
        last_tick = time.perf_counter()
        last_emit = time.perf_counter()
        sim_accum_ms = 0.0
        replay_accum_ms = 0.0

        while not self._stop_event.is_set():
            drained = False
            while True:
                try:
                    name, payload = self._cmd_queue.get_nowait()
                except queue.Empty:
                    break
                drained = True
                self._handle_command(name, payload)

            now = time.perf_counter()
            dt_ms = min(100.0, (now - last_tick) * 1000.0)
            last_tick = now

            if self._running:
                sim_accum_ms += dt_ms * self._speed
                step_chunk = 25
                stepped = False
                max_steps = 4
                steps = 0
                while sim_accum_ms >= step_chunk and steps < max_steps:
                    self._sim.step(step_chunk)
                    hud_light = self._sim.hud_snapshot(
                        bot_id=BOT_ACCOUNT_ID,
                        depth=8,
                        tape_limit=64,
                        candle_limit=1,
                        history_limit=1,
                    )
                    self._bot.on_step(self._sim, hud_light)
                    sim_accum_ms -= step_chunk
                    replay_accum_ms += step_chunk
                    stepped = True
                    steps += 1

                if stepped and (now - last_emit) >= 0.033:
                    should_record = replay_accum_ms >= 50.0
                    if should_record:
                        replay_accum_ms = 0.0
                    self._capture_snapshot(record_replay=should_record)
                    self.snapshot_ready.emit()
                    last_emit = now
            elif not drained:
                self._stop_event.wait(0.015)
                continue

            self._stop_event.wait(0.008)