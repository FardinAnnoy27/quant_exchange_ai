# Quant Exchange AI

Low-latency **Rust CLOB matching engine** simulator paired with a **60 FPS PyQt6 HUD**, **live public `BTCUSDT` L2 microstructure research lab**, **ONNX hot-reload inference**, and an **honest ML evaluation harness** designed to catch overfitting and fee-drag traps instead of hiding them.

> **Disclaimer:** Research, simulation, and portfolio engineering project only. Not financial advice, not tuned for live profitability, and no real-money keys are required to run.

<!--
Add 2-3 screenshots from snapshots/ into docs/, then uncomment:
![Simulated Rust CLOB HUD](docs/hud_sim.png)
![Live BTCUSDT Research Lab](docs/live_lab.png)
-->

## Architecture

```text
+-----------------------+      PyO3 / Maturin      +-----------------------------+
|  engine-rs (Rust)     | <----------------------> |  Python Engine & Risk Core  |
|  CLOB matching engine |                          |  WAL parity, Chaos Lab,     |
+-----------------------+                          |  Deterministic A/B Arena    |
                                                   +--------------+--------------+
+-----------------------+      Public WS (No Key)                 |
|  Binance Vision /     | ----------------------------------------+
|  Bybit L2 Parser      |                          +--------------v--------------+
+-----------------------+                          |  60 FPS PyQt6 HUD           |
                                                   |  OHLC, L2 Depth, Tape, PnL, |
+-----------------------+      Optional Demo REST  |  LIVE LAB (Tab A + Tab B)   |
|  DemoBrokerAdapter    | <----------------------> +--------------+--------------+
|  (Allowlisted Demo    |                                         |
|   API endpoints only) |                          +--------------v--------------+
+-----------------------+                          |  Research & ONNX Pipeline   |
                                                   |  CSV Recorder -> Downsample |
                                                   |  -> Purged Split -> ONNX    |
                                                   |  -> 3-Horizon Scorecard     |
                                                   +-----------------------------+
```

## Key Features

- **Rust CLOB + PyO3 Bridge (`SIM: RUST CLOB`):** Price-time priority matching engine bridged into Python via Maturin, tested end-to-end with WAL replay parity checks and risk gates.
- **60 FPS PyQt6 Terminal HUD:** Real-time OHLC candles, L2 order book with FIFO queue markers, cumulative depth, trade tape, latency histogram, inventory/PnL panel, replay scrubber, and Chaos Lab shocks (`FLASH CRASH`, `WHALE BUY/SELL`, `TOXIC FLOW`, `LAT +120ms`, `SPREAD SHOCK`, `KILL SWITCH`).
- **Deterministic Bot Arena:** Compares 3 market-making bot tiers (including ONNX AI) across deterministic episodes with strict zero-leakage feature extraction and zero-beta PnL invariants.
- **Live Public `BTCUSDT` L2 Lab (No API Key Required):**
  - Connects to public Binance Vision WebSocket (`BINANCE-VISION · PAPER`) with conservative paper fills and thread-safe command draining.
  - Crash-safe CSV L2 feature recorder (`data/live_recordings/`).
  - 3-horizon shadow prediction scorecard (`500 ms`, `2000 ms`, `5000 ms`) with `SPOT 10bps`, `BNB 7.5bps`, and `FUT 2bps` round-trip fee presets.
  - One-click `TRAIN BTC ONNX` worker with time-grid downsampling (`1000ms`, `500ms`, `250ms`, `RAW`), purged chronological `70/15/15` split, ONNX parity verification, and hot-reload.
- **Optional Exchange Demo Execution (`Tab B`):** Strictly allowlisted to `demo-api.binance.com` and `api-demo.bybit.com` with memory-only credentials (never written to disk), rounding guards, default `0.001 BTC` / `$250` notional safety caps, and `cancel_all` kill switch integration.

## Verified Benchmarks & Honest Research Findings

All metrics below are measured directly on Windows (`Python 3.14.6`, `pytest-9.2.0`):

| Metric | Value | Notes |
|---|---:|---|
| Automated test suite | `21 passed in 4.42s` | Phases 1–6, zero warnings |
| Simulated Rust CLOB throughput | `356K OPS/S` | HUD `SIM: RUST CLOB` mode |
| Simulated matching latency | `p50 1.3 µs / p99 23.5 µs` | Rust CLOB matching path |
| Live BTC end-to-end latency | `p50 87.2 µs / p99 1,040.7 µs` | Improved from `p50 556.5 / p99 28,021.9 µs` after removing duplicate `hud_snapshot()` calls |
| ONNX parity (sklearn vs ORT) | `5.96e-08` – `1.79e-07` | Checked automatically before saving |

### Catching Short-Sample Overfitting & Fee Drag

Raw tick-level L2 data produces heavily overlapping labels and misleadingly high headline scores. Adding **time-grid downsampling**, **purged chronological splits**, and a **majority-class baseline gate** revealed what actually happens on short `BTCUSDT` recordings:

| Experiment | Data / Grid | Threshold (`tau`) | Model | `TEST acc` | Majority Baseline | `edge_vs_maj` | `macro_f1` |
|---|---|---:|---|---:|---:|---:|---:|
| 68s single-regime burst | `8,493` raw ticks | `0.20 bps` | `mlp_32_16` | `0.880` | — | — | `0.825` |
| Two-way burst | `15,738` raw ticks | `0.20 bps` | `logreg` | `0.731` | `0.536` | `+0.195` | `0.505` |
| Downsampled `250ms` grid | `21,190` → `790` buckets | `1.00 bps` | `gbdt_60_d3` | `0.6034` | `0.6466` | **`-0.0431`** | `0.4112` |

**Takeaways:**
1. On raw overlapping ticks during a ~2-minute two-way move (`TRAIN [6342, 972, 6650]`, `VAL [1085, 268, 1585]`, `TEST [1663, 293, 1144]`), `logreg` beat the majority baseline (`0.731` vs `0.536`), while `FLAT` made up under 10% of rows (pulling macro F1 down to `0.505`).
2. Once downsampled to a cleaner `250ms` grid (`790` buckets, `val` having only `8` `UP` rows) at `tau=1.00 bps`, `gbdt_60_d3` **underperformed** the constant `"always FLAT"` baseline (`0.6034` vs `0.6466`, `log_loss=0.9645`) — confirming that short single-session captures cannot establish real out-of-sample alpha.
3. **Fee wall:** Typical `2s` `BTCUSDT` absolute median mid-price moves were **`1.00–1.68 bps`**, far smaller than round-trip retail fees (`SPOT 10bps` = `20 bps` RT, `BNB 7.5bps` = `15 bps` RT, `FUT 2bps` = `4 bps` RT). Short-horizon signals are viable only for passive maker/adverse-selection logic or longer horizons.

## Quickstart (Windows PowerShell)

```powershell
# 1. Activate environment (Rust + Maturin build of engine-rs already installed editable)
.\.venv\Scripts\Activate.ps1

# 2. Run full test suite (Phases 1-6)
python -m pytest -v

# 3. Launch the 60 FPS terminal HUD
python -m app.main
```

### Live BTCUSDT Research Workflow (No API Key)

1. Click **`LIVE LAB`** in the top bar → click **`SWITCH TO LIVE: BTCUSDT`**.
2. In **`A · RECORDER & SCORECARD`**, click **`START RECORDING`** (keep feed unpaused).
3. Watch live `500 ms` / `2000 ms` / `5000 ms` hit rates and net-after-fee markouts across `SPOT 10bps`, `BNB 7.5bps`, and `FUT 2bps`.
4. After collecting data, click **`TRAIN BTC ONNX`** or run via CLI:

```powershell
python training\train_live_btc.py --resample-ms 1000 --tau-bps 1.0 --horizon-ms 2000
```

### Optional: Bring-Your-Own Demo Exchange API (`Tab B`)

Credentials stay strictly in RAM (never written to disk) and clients reject non-demo domains:

```powershell
$env:BINANCE_DEMO_API_KEY    = "your_demo_key"
$env:BINANCE_DEMO_API_SECRET = "your_demo_secret"
# Or for Bybit V5 Demo:
# $env:BYBIT_DEMO_API_KEY    = "your_demo_key"
# $env:BYBIT_DEMO_API_SECRET = "your_demo_secret"
python -m app.main
```

## Project Layout

```text
quant_exchange_ai/
├── engine-rs/         # Rust CLOB matching engine & PyO3/Maturin bindings
├── app/
│   ├── bots/          # Feature extractor & 3-tier market-making bots
│   ├── core/          # Config, metrics, live WS feed, recorder, scorecard & demo brokers
│   ├── ui/            # 60 FPS PyQt6 HUD, widgets, Arena & Live Lab dialogs
│   └── main.py        # Application entrypoint
├── training/          # Real-data BTCUSDT trainer & ONNX export (train_live_btc.py)
├── tests/             # End-to-end pytest suite (engine, sim, HUD, bots, live, unified lab)
├── data/              # Local CSV output directory (ignored by git)
├── docs/              # Portfolio screenshots for README
└── models/            # ONNX models & calibration metadata
```

## Roadmap

- Multi-hour / multi-regime L2 recording in **Parquet / Polars** with walk-forward validation
- Richer microstructure features (multi-level OFI, trade toxicity, realized volatility) and **Avellaneda-Stoikov** inventory-aware quoting
- Pure-Rust replay benchmarks, lock-free queues, and **GitHub Actions CI** (`cargo test` + `pytest`)
- Optional WebSocket execution & automated drawdown/stale-book circuit breakers