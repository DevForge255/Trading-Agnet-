# Autonomous Self-Learning Trading Agent

An autonomous, multi-stock NSE equity trading agent built with **LangGraph**, **PostgreSQL long-term memory**, **OpenAI structured outputs**, and **LangSmith observability**. It evaluates 15-minute intraday candles during Indian market hours (`09:15–15:30 IST`), generates End-of-Day (EOD) tactical watch-plans after market close, and runs weekly Saturday performance evaluations to derive self-learning reflexion rules.

---

## Architecture Graph

![Trading Agent LangGraph Architecture](./trading_graph.png)

### Execution Flow
- **Start Gate Router (`route_at_start`):**
  - `eval_active == True` (Saturday or `--eval`) → `eval_node` → `END`
  - `eval_active == False` → `retrieve_stock_data` → `calculate_indicators` → **Cadence Router (`route_after_calculation`)**
    - `trade_active == True` (Market hours or `--live`) → `intraday_decision` → `END`
    - `trade_active == False` (Market closed or `--eod`) → `eod_decision` → `END`

---

## Key Features

- **Quantitative Indicator Engine (`Agent/calculation_node.py`):**
  - **20 EMA:** 15-minute 20 EMA for intraday momentum & daily 20 EMA for EOD swing structure.
  - **VWAP:** Cumulative daily session VWAP (resets at `09:15 AM IST`) for intraday + 20-day anchored VWAP (`vwap_20d`) for EOD.
  - **RVOL & ATR(14):** Relative volume against 20-period average + dynamic 14-day ATR risk boundaries (`2× ATR` Stop-Loss, `4× ATR` Take-Profit).
  - **Market Benchmark (`^NSEI`):** Live Nifty 50 trend classification (`Bullish`, `Bearish`, `Sideways / Choppy`) using 20 EMA slope.
  - **Smart Completed-Candle Guard (`Agent/retrieving_node.py`):** Automatically skips newly opened incomplete 15m candles (`open_time + 15m > now_ist` or `Volume == 0`) to prevent `RVOL = 0` glitches.

- **Trade Lifecycle & Position Management (`Agent/intraday_execution_node.py`):**
  - Unique UUID tracking (`trade_id`), 1% risk-budget position sizing, and automated PnL calculation on exit.
  - **Same-Trade Scale-In:** Supports averaging into open positions with weighted average price, tranche logging (`additions`), upward-only trailing stop-loss, and safety caps (`MAX_BUY_TRANCHES = 3`, `MAX_POSITION_CAPITAL = ₹50,000`).

- **Multi-Stock Parallel Execution (`Agent/agent_assembler.py`):**
  - Runs multiple NSE tickers concurrently using `ThreadPoolExecutor` with isolated per-stock `AgentState`, unique `thread_id` (`trade_stream_<TICKER>`), and a shared thread-safe PostgreSQL `ConnectionPool`.
  - Reads default tickers from `.env` (`WATCHLIST=ETERNAL.NS,ONGC.NS`) when no CLI arguments are provided.

- **Long-Term Memory & Weekly Self-Learning (`Agent/eval_node.py`):**
  - Persists full multi-day state via LangGraph `PostgresSaver`.
  - Weekly Saturday audit computes Win Rate, Profit Factor, Gross Profit/Loss, and Net PnL across completed trades only, injecting derived reflexion guardrails into next week's decisions.

- **Observability & Dev Tooling:**
  - **LangSmith Tracing:** Full LangGraph + OpenAI prompt/token/latency tracing via `wrap_openai`.
  - **LangGraph Studio:** Ready-to-run `langgraph.json` for interactive graph visualization & debugging.

---

## Project Structure

```text
├── Agent/
│   ├── agent_assembler.py          # LangGraph assembly, CLI parser, multi-stock parallel runner
│   ├── retrieving_node.py          # yfinance 15m/1d + Nifty 50 (^NSEI) retrieval with incomplete-candle guard
│   ├── calculation_node.py         # 20 EMA, Intraday/20D VWAP, RVOL, ATR(14), Nifty 50 benchmark
│   ├── intraday_execution_node.py  # Tier 3 Intraday decision engine + trade lifecycle & scale-in
│   ├── eod_tactical_node.py        # Tier 2 EOD tactical analysis & next-day watch-plan
│   ├── eval_node.py                # Weekly Saturday performance audit & reflexion critic
│   └── llm_utils.py                # Skill loader + LangSmith-wrapped OpenAI client
├── skills/                         # Modular Markdown skill prompts (Tier 1, Tier 2, Tier 3)
├── test/                           # Unit tests (trade lifecycle, scale-in, eval, VWAP/Nifty, parallel runner)
├── Dockerfile                      # Production Python 3.14-slim container
├── langgraph.json                  # LangGraph Studio configuration
├── requirements.txt                # Pinned Python dependencies
└── .env.example                    # Environment variable template
```

---

## Quick Start

### 1. Environment Setup
Copy `.env.example` to `.env` and fill in your API keys, PostgreSQL URI, and watchlist:
```bash
cp .env.example .env
```

### 2. Run Locally
```bash
# Auto-detect mode (Live Intraday / EOD / Saturday Eval) using WATCHLIST from .env
.venv/bin/python Agent/agent_assembler.py

# Run specific stocks in parallel
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS ONGC.NS RELIANCE.NS --workers 4

# Force a specific mode
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS ONGC.NS --eod
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS ONGC.NS --eval
```

### 3. Run Unit Tests
```bash
.venv/bin/python -m unittest discover -s test -v
```

### 4. Run with Docker
```bash
# Build for Linux x86_64 (GCP / AWS VM)
docker buildx build --platform linux/amd64 -t trading_agent:latest --load .

# Run using WATCHLIST & credentials from .env
docker run --rm --env-file .env trading_agent:latest
```

### 5. Visualize in LangGraph Studio
```bash
.venv/bin/langgraph dev
```
