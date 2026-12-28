# Architecture Specification: Self-Learning Positional Trading Agent with Reflexion Loop

---

## 1. Executive Summary & Vision

The objective of this project is to build an autonomous, self-reflective positional trading journal and decision-support system. Rather than relying on rigid single-indicator heuristics or black-box trading bots, this system mirrors the **Reflexion (Verbal Reinforcement Learning)** and **FinMem/FinRobot** architectures documented in AI research:

1. **Structured Rationale Capture:** Storing human-readable reasoning (`Buy Why` / `Sell Why`) alongside raw quantitative data (OHLC, Moving Averages, RVOL, ATR).
2. **Automated Post-Trade Attribution (Eval Node):** Triggered immediately upon position closure to calculate real P&L and categorize execution outcomes.
3. **Loss Reflection & Memory Feedback:** Generating natural language post-mortems for losing or sub-optimal trades, grouping them by pattern tags, and feeding those lessons into the Decision Node's operational rules.
4. **Trajectory Tracking:** Tracking rolling weekly accuracy, Profit Factor, and Expectancy to observe whether the agent's performance curve is improving over time.

---

## 2. End-to-End System Flow Diagram

```
 [ Market Data Feeds ]
 (yfinance / jugaad-data)
           │
           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Data Retrieval & Computation Node (Python / pandas-ta)  │
 │ • OHLCV Data                                            │
 │ • Trend: 200 EMA & 50 EMA                               │
 │ • Institutional Volume: RVOL = Volume / Vol_20MA        │
 │ • Volatility: ATR(14) & Bollinger Squeeze               │
 └─────────────────────────┬───────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Decision Node (LLM + Dynamic Operational Rules)         │
 │ • Evaluates Checklist (Price > 200 EMA, Green, RVOL)    │
 │ • Injects Memory Buffer (Top active reflection rules)   │
 │ • Generates Trade Proposal with "Buy Why"               │
 └─────────────────────────┬───────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Trade Logging & Execution Store (DB: SQLite / Lumen)    │
 │ • Buy Table: id, price, stock, time, buy_why            │
 └─────────────────────────┬───────────────────────────────┘
                           │  (Position Closes)
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Sell Event Trigger: POST /trade/sell                    │
 │ • Sell Table: id, price, stock, time, sell_why, how     │
 └─────────────────────────┬───────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Evaluation Node (Eval Engine)                           │
 │ • P&L Check: Net Profit vs. Loss                        │
 │ • If Loss / Sub-optimal: Trigger Critic LLM             │
 │ • Critic analyzes gap between "Buy Why" & actual exit   │
 │ • Categorizes error with Tag (e.g., FalseBreakout)      │
 └─────────────────────────┬───────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Reflection & Parameter Feedback Loop                    │
 │ • Generates constructive positive constraint            │
 │ • Updates Dynamic Rules Memory / Rules Buffer           │
 └─────────────────────────┬───────────────────────────────┘
                           │
                           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Weekly Trajectory Audit (Cron Worker)                   │
 │ • Calculates: Win Rate %, Profit Factor, Expectancy     │
 │ • Generates rolling performance curve (Days vs. Return) │
 └─────────────────────────────────────────────────────────┘
```

---

## 3. Database Architecture & Schema

The schema directly implements the tabular structures designed in your notebook notes, linking orders by unique position identifiers.

### A. Buy Table (`trades_buy`)
Stores initial position execution and technical context.

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | VARCHAR(36) / PK | Unique trade execution identifier |
| `stock_name` | VARCHAR(32) | Ticker symbol (e.g., `ZOMATO.NS`, `TATASTEEL.NS`) |
| `buy_price` | DECIMAL(10, 2) | Purchase price per share |
| `quantity` | INTEGER | Number of shares allocated |
| `buy_time` | TIMESTAMP | Execution timestamp |
| `buy_why` | TEXT | Natural language rationale & technical checklist log |
| `ema_200_at_buy` | DECIMAL(10, 2) | 200 Exponential Moving Average at entry |
| `rvol_at_buy` | DECIMAL(5, 2) | Relative Volume at entry ($V / V_{20\text{MA}}$) |
| `atr_at_buy` | DECIMAL(10, 2) | ATR(14) value used to calibrate stop-loss |

### B. Sell Table (`trades_sell`)
Stores the exit parameters once the position is closed.

| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | VARCHAR(36) / FK | References `trades_buy.id` |
| `stock_name` | VARCHAR(32) | Ticker symbol |
| `sell_price` | DECIMAL(10, 2) | Exit price per share |
| `sell_time` | TIMESTAMP | Exit timestamp |
| `sell_why` | TEXT | Exit rationale (e.g., Target hit, Stop-loss breached) |
| `exit_mode` | VARCHAR(32) | Strategy: `Trailing_Stop`, `Target_Reached`, `Emergency_Exit` |

### C. Consolidated Evaluation & Reflection Table (`trade_evaluations`)
Generated by the Eval Node to link trade lifecycle and store AI feedback.

| Column | Type | Description |
| :--- | :--- | :--- |
| `trade_id` | VARCHAR(36) / PK | References `trades_buy.id` |
| `pnl_amount` | DECIMAL(10, 2) | $(P_{\text{sell}} - P_{\text{buy}}) \times \text{Quantity}$ |
| `pnl_percentage` | DECIMAL(6, 2) | $((P_{\text{sell}} - P_{\text{buy}}) / P_{\text{buy}}) \times 100$ |
| `outcome` | ENUM | `PROFIT`, `LOSS`, `BREAKEVEN` |
| `error_tag` | VARCHAR(64) | Category: `ResistanceRejection`, `LowVolumeTrap`, etc. |
| `critic_explanation` | TEXT | LLM post-mortem analyzing why the trade failed |
| `derived_rule` | TEXT | Actionable constructive rule to inject into future prompts |

---

## 4. Quantitative & Technical Indicator Calculations

The system computes four quantitative parameters to ground all decisions:

### 1. 200 Exponential Moving Average (Trend Baseline)
* **Multiplier:** $K = \frac{2}{200 + 1} \approx 0.00995$
* **Formula:** $\text{EMA}_t = (\text{Price}_t \times K) + (\text{EMA}_{t-1} \times (1 - K))$
* **Rule:** Long positions require $\text{Close} > 200\text{ EMA}$. Buying below 200 EMA treats the level as overhead resistance (ceiling).

### 2. Relative Volume (RVOL — Smart Money Footprint)
* **20-Day Average Volume:** $V_{20\text{MA}} = \frac{1}{20} \sum_{i=1}^{20} \text{Volume}_i$
* **Formula:** $\text{RVOL} = \frac{\text{Current Volume}}{V_{20\text{MA}}}$
* **Rule:** High-probability breakouts require $\text{RVOL} \ge 1.5$ on a **Green Day** ($\text{Close} > \text{Open}$).

### 3. Average True Range (ATR 14 — Dynamic Volatility)
* **True Range ($TR$):** $\max(\text{High} - \text{Low},\ |\text{High} - \text{Close}_{\text{prev}}|,\ |\text{Low} - \text{Close}_{\text{prev}}|)$
* **$\text{ATR}_{14}$:** 14-period SMA of $TR$.
* **Initial Stop-Loss Rule:** $\text{Stop-Loss} = \text{Entry Price} - (2 \times \text{ATR}_{14})$

---

## 5. Evaluation & Trajectory Metrics (Weekly Trajectory Engine)

Instead of relying solely on Win Rate (which can obscure catastrophic single-trade losses), the weekly audit worker measures three core metrics over a rolling 7-day and 30-day window:

### 1. Win Rate (Accuracy %)
$$\text{Win Rate} = \left(\frac{\text{Winning Trades}}{\text{Total Trades}}\right) \times 100$$

### 2. Profit Factor
$$\text{Profit Factor} = \frac{\sum \text{Gross Profits}}{\sum \text{Gross Losses}}$$
* **Health Benchmarks:**
  * $< 1.0$: System is losing capital (Alpha decay active).
  * $1.0 - 1.5$: Marginal performance / fragile.
  * $> 1.5$: Robust edge; critique loop is working.

### 3. Trajectory Plotting
* **X-Axis:** Elapsed Trading Weeks / Days.
* **Y-Axis:** Cumulative Realized P&L and Rolling Profit Factor.
* **Goal:** A rising slope indicates successful self-learning and reduced recurring errors.

---

## 6. Open-Source Ecosystem Integration

Rather than building data fetching and mathematical routines from scratch:

1. **Market Data Ingestion:**
   * `yfinance`: Free historical and end-of-day OHLCV data for NSE/BSE tickers (`SYMBOL.NS`).
   * `jugaad-data`: Direct raw NSE Bhavcopy and index historical data.
2. **Technical Math Engine:**
   * `pandas-ta`: High-performance pandas integration for calculating EMA, RVOL, ATR, and Bollinger Bands with one-line calls.
   * `TA-Lib`: Optional ultra-fast C-wrapper for high-throughput backtesting.
3. **Backend Service:**
   * **Lumen (PHP/Laravel Microframework):** Handles high-speed API endpoints (`POST /buy`, `POST /sell`), database migrations, and triggers background Queue Jobs for asynchronous LLM evaluation calls.
4. **Agent Research Foundations:**
   * **Reflexion (Shinn et al.):** The theoretical foundation for verbal self-correction from failure logs.
   * **FinRobot / TradeLLM:** Structural benchmarks for agentic multi-persona financial analysis.