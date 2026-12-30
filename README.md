<div align="center">

# Autonomous Self-Learning Trading Agent

**Multi-Stock NSE Intraday & Swing Execution Engine powered by LangGraph, Dynamic Skill Routing, Redis Caching & PostgreSQL Long-Term Memory**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![OpenAI](https://img.shields.io/badge/OpenAI-Structured_Outputs-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Long_Term_Memory-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Redis](https://img.shields.io/badge/Redis-Skill_Cache-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-00B388?style=for-the-badge)](https://smith.langchain.com/)
[![Docker](https://img.shields.io/badge/Docker-linux%2Famd64-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Unit_Tests-20_Passing-2EA44F?style=for-the-badge)](./test)

</div>

---

## Overview

An autonomous, self-learning Indian equity (**NSE**) trading agent designed for disciplined 15-minute intraday execution, End-of-Day (EOD) tactical planning, and weekly Saturday performance self-reflection.

Instead of cramming conflicting trading rules into a single static prompt, the agent **preloads modular Markdown skills into Redis** at startup, uses a **dedicated LLM Skill Router** to classify the live market regime on every 15-minute candle, and **fuses only the relevant playbook** into the execution prompt—all while running multiple stocks concurrently via `ThreadPoolExecutor` over a shared PostgreSQL `ConnectionPool`.

---

## Architecture Graph

<div align="center">
  <img src="./trading_graph.png" alt="Trading Agent LangGraph Architecture" width="760" />
</div>

<br />

| Cadence Mode | Trigger Condition | Graph Path |
| :--- | :--- | :--- |
| **Live Intraday** | Mon–Fri `09:15–15:30 IST` or `--live` | `retrieve_stock_data` → `calculate_indicators` → **`skill_router`** → **`intraday_decision`** → `END` |
| **EOD Tactical** | After `15:30 IST` or `--eod` | `retrieve_stock_data` → `calculate_indicators` → **`eod_decision`** → `END` |
| **Weekly Audit** | Saturday or `--eval` | **`eval_node`** → `END` |

---

## Dynamic Skill Router & Redis Skill Cache

To prevent *context rot* and conflicting strategy signals across changing market regimes, intraday execution uses **Just-in-Time Regime Skill Routing**:

1. **Startup Preload (`Agent/skill_cache.py`):** Scans `skills/` recursively and caches every `.md` playbook in **Redis** as Key-Value pairs (`skill:<relative_path>` → content) in a single pipeline call, with automatic in-memory fallback if Redis is offline.
2. **Regime Router Node (`Agent/skill_router_node.py`):** Evaluates `20 EMA`, `VWAP`, `RVOL`, `15m ATR(14)`, `Nifty 50`, recent EOD posture, and open-position status to select the single best skill + a concise `why_cause`. Enforces a strict `SKILL_ROUTER_TIMEOUT` (default `6.0s`) with automatic fallback to `skill_3_execution_decision_engine.md`.
3. **Zero-I/O Prompt Fusion (`Agent/intraday_execution_node.py`):** Retrieves the routed skill directly from **Redis (`get_skill_from_cache`)**, fuses it with the base execution philosophy, and logs `selected_skill` + `skill_router_why` on every decision for LangSmith & weekly auditing.

| Routed Skill Key | Market Regime & Tactical Lens |
| :--- | :--- |
| `intraday/momentum_breakout.md` | Bullish expansion, breakouts, and strong relative strength above both 20 EMA & VWAP |
| `intraday/vwap_pullback.md` | Constructive uptrends pulling back calmly toward VWAP / 20 EMA on quieter volume |
| `intraday/choppy_sideways.md` | Sideways whipsaw markets (flat 20 EMA tangled with VWAP) — capital preservation focus |
| `intraday/bearish_defensive.md` | Weak stocks trading below 20 EMA / VWAP under overhead supply & bearish index drag |
| `intraday/open_position_manager.md` | Active `OPEN` positions — `HOLD` discipline, trailing risk, selective scale-in, or `SELL` |
| `skill_3_execution_decision_engine.md` | Balanced base fallback playbook (used automatically on router timeout / error) |

---

## Core Engineering Highlights

### Quantitative Indicator Engine (`Agent/calculation_node.py`)
| Indicator | Intraday (`15m`) | EOD (`1d`) | Purpose |
| :--- | :--- | :--- | :--- |
| **20 EMA** | 15-minute `20 EMA` | Daily `20 EMA` | Short-to-medium trend structure & momentum bias |
| **VWAP** | Cumulative session VWAP (resets `09:15 IST`) | 20-day Anchored VWAP (`vwap_20d`) | Institutional fair value & cost basis |
| **ATR(14)** | True 15-minute `ATR(14)` | Daily `ATR(14)` | Timeframe-matched stop-loss (`2× ATR`) & target (`4× ATR`) |
| **RVOL** | 20-candle 15m Relative Volume | 20-day Relative Volume | Institutional volume participation check |
| **Market Benchmark** | Nifty 50 (`^NSEI`) 15m 20 EMA trend | Nifty 50 (`^NSEI`) Daily 20 EMA trend | Broad market tailwind / headwind (`Bullish` / `Bearish` / `Sideways`) |

### Production Safeguards & Lifecycle
- **Smart Completed-Candle Guard (`Agent/retrieving_node.py`):** Automatically skips newly opened incomplete 15m candles (`open_time + 15m > now_ist` or `Volume == 0`) to eliminate `RVOL = 0` glitches—while using timestamp-only checks for zero-volume indices (`^NSEI`).
- **Stale EOD Plan Filtering:** Ignores historical EOD watch-plans older than 4 days so outdated price triggers never block live setups.
- **Same-Trade Scale-In & Risk Caps:** Supports averaging into open positions under the same `trade_id` with weighted average entry price, tranche history (`additions`), upward-only trailing stop-loss, and hard caps (`MAX_BUY_TRANCHES = 3`, `MAX_POSITION_CAPITAL = ₹50,000`).
- **Multi-Stock Concurrency (`Agent/agent_assembler.py`):** Runs multiple NSE stocks in parallel via `ThreadPoolExecutor` with per-stock error isolation, unique `thread_id` (`trade_stream_<TICKER>`), and a shared thread-safe PostgreSQL `ConnectionPool`.
- **Self-Learning Reflexion Loop (`Agent/eval_node.py`):** Weekly Saturday audit computes Win Rate, Profit Factor, Gross Profit/Loss, and Net PnL strictly on completed trades and injects derived guardrails into next week's intraday decisions.

---

## Project Structure

```text
├── Agent/
│   ├── agent_assembler.py          # LangGraph assembly, CLI parser, Redis init & multi-stock ThreadPoolExecutor
│   ├── retrieving_node.py          # yfinance 15m/1d + Nifty 50 (^NSEI) fetcher with incomplete-candle guard
│   ├── calculation_node.py         # 20 EMA, Session/20D VWAP, RVOL, 15m/1d ATR(14), Nifty 50 benchmark
│   ├── skill_cache.py              # Redis KV skill cache initializer + O(1) lookup with in-memory fallback
│   ├── skill_router_node.py        # Dynamic LLM regime skill router with 6s timeout & base-skill fallback
│   ├── intraday_execution_node.py  # Tier 3 execution engine + Redis skill fusion + scale-in lifecycle
│   ├── eod_tactical_node.py        # Tier 2 EOD analysis & next-day watch-plan generator
│   ├── eval_node.py                # Weekly Saturday performance audit & reflexion critic
│   └── llm_utils.py                # Cached skill loader + LangSmith-wrapped OpenAI client
├── skills/
│   ├── intraday/                   # 5 modular regime-specific intraday playbooks (preloaded into Redis)
│   ├── skill_2_end_of_day_tactical_context_analysis.md
│   └── skill_3_execution_decision_engine.md
├── test/                           # 20 unit tests (lifecycle, scale-in, eval, VWAP/Nifty, parallel, Redis, router)
├── Dockerfile                      # Production Python 3.14-slim image
├── langgraph.json                  # LangGraph Studio configuration
├── requirements.txt                # Pinned Python dependencies
├── trading_graph.png               # LangGraph Studio architecture diagram
└── .env.example                    # Environment configuration template
```

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Add OPENAI_API_KEY, POSTGRES_DB_URI, REDIS_URL, LANGSMITH_API_KEY, and WATCHLIST
```

### 2. Run Locally
```bash
# Auto-detect mode (Intraday / EOD / Saturday Eval) using WATCHLIST from .env
.venv/bin/python Agent/agent_assembler.py

# Run multiple NSE stocks in parallel
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS TRENT.NS BAJFINANCE.NS RELIANCE.NS --workers 4

# Force a specific mode
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS ONGC.NS --eod
.venv/bin/python Agent/agent_assembler.py ETERNAL.NS ONGC.NS --eval
```

### 3. Run Unit Tests (`20/20`)
```bash
.venv/bin/python -m unittest discover -s test -v
```

### 4. Docker Deployment (`linux/amd64` for GCP / AWS VM)
```bash
# Build & push cross-platform image
docker buildx build --platform linux/amd64 -t trading_agent:latest --load .

# Run container (reads WATCHLIST & credentials from .env)
docker run --rm --env-file .env trading_agent:latest
```

### 5. Interactive Debugging in LangGraph Studio
```bash
.venv/bin/langgraph dev
```
