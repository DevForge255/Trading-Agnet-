from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

# Suppress minor external library deprecation warnings (e.g. yfinance Pandas warnings)
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import END, StateGraph

# Ensure Agent folder is in sys.path for direct imports
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

# Import individual nodes
from retrieving_node import retrieve_stock_data_node
from calculation_node import calculate_indicators_node
from yearly_macro_node import yearly_macro_node
from eod_tactical_node import eod_decision_node
from intraday_execution_node import intraday_decision_node
from eval_node import eval_node
from skill_cache import init_skill_cache
from skill_router_node import skill_router_node

# LangGraph Long-Term PostgreSQL Memory Imports
import os
from dotenv import load_dotenv
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()

POSTGRES_DB_URI = os.getenv(
    "POSTGRES_DB_URI", "postgresql://localhost:5432/trading_agent_db"
).strip()


def get_postgres_connection_pool(max_size: int = 10):
    """
    Initializes thread-safe psycopg ConnectionPool with autocommit=True for LangGraph PostgresSaver.
    """
    return ConnectionPool(conninfo=POSTGRES_DB_URI, max_size=max(10, max_size), kwargs={"autocommit": True})


# Lock to keep parallel multi-stock cycle summaries cleanly separated in stdout
_summary_print_lock = threading.Lock()


# =====================================================================
# 1. Central Agent State Definition (Single Source of Truth)
# =====================================================================

class AgentState(TypedDict, total=False):
    ticker: str
    trade_active: bool                  # Passed from outside (True = Intraday 15m, False = EOD/Macro)
    eval_active: bool                   # Passed from outside (True = Saturday Weekly Evaluation Mode)
    stock_data: Dict[str, Any]          # Daily 1y OHLCV + Indicators + yearly_stock_data
    intraday_stock_data: Dict[str, Any] # Live 15m Candle Snapshot + Intraday Indicators
    year_analysis: List[Dict[str, Any]] # Tier 1 Macro Structural Analysis History
    eod_analysis: List[Dict[str, Any]]  # Tier 2 EOD Tactical Analysis History
    intraday_decision: List[Dict[str, Any]] # Tier 3 Execution Decisions (BUY/SELL/WAIT/HOLD)
    selected_skill: str                 # Routed intraday skill key from skill_router_node
    skill_router_why: str               # Concise reason why skill_router_node picked this skill
    skill_router_fallback: bool         # True if skill_router_node fell back to base skill
    weekly_eval: List[Dict[str, Any]]   # Weekly Evaluation Audit Records


# =====================================================================
# 2. Smart Cadence Router Logic
# =====================================================================

def route_at_start(state: AgentState) -> str:
    """
    Start Gate Router (Matches Flowchart):
    1. Check for eval:
       * If eval_active == True (Saturday Audit or --eval) -> Route to 'eval_node' -> END.
       * If eval_active == False -> Route to 'retrieve_stock_data' -> continue normal flow.
    """
    if state.get("eval_active"):
        print("\n[Start Router] eval_active=True detected -> Routing to Eval Node.")
        return "eval_node"
    return "retrieve_stock_data"


def route_after_calculation(state: AgentState) -> str:
    """
    Cadence Router:
    1. If trade_active == True -> Route immediately to Intraday Decision Engine.
    2. If trade_active == False -> Route directly to Tier 2 EOD Decision Node.
       (Yearly Macro Analysis is detached/bypassed to conserve tokens).
    """
    ticker = state.get("ticker", "UNKNOWN")

    # Branch 1: Live Market Hours -> Route through Skill Router first, then Intraday Decision
    if state.get("trade_active"):
        print(f"\n[Smart Router] trade_active=True detected -> Routing to Skill Router -> Tier 3 Intraday Decision Node.")
        return "skill_router"

    # Branch 2: EOD / Market Closed Mode (Yearly Macro bypassed to conserve tokens)
    print(f"\n[Smart Router] Market closed (trade_active=False).")
    print("[Smart Router] Yearly Macro analysis is detached to conserve tokens. Routing directly to Tier 2 EOD Decision Node.")
    return "eod_decision"


# =====================================================================
# 3. Graph Assembly & Compilation Logic
# =====================================================================

def build_trading_agent_graph(checkpointer=None):
    """
    Assembles the complete decoupled trading agent workflow with optional PostgreSQL checkpointer:
    [Start Router]
        * If eval_active == True  -> [eval_node] -> END
        * If eval_active == False -> [retrieve_stock_data] -> [calculate_indicators] -> [Smart Router]
            * If trade_active == True  -> [intraday_decision] -> END
            * If trade_active == False -> [eod_decision] -> END (Yearly bypassed for token efficiency)
    """
    builder = StateGraph(AgentState)

    # 1. Add functional nodes (yearly_macro_node kept in repo but detached from graph)
    builder.add_node("eval_node", eval_node)
    builder.add_node("retrieve_stock_data", retrieve_stock_data_node)
    builder.add_node("calculate_indicators", calculate_indicators_node)
    builder.add_node("skill_router", skill_router_node)
    builder.add_node("eod_decision", eod_decision_node)
    builder.add_node("intraday_decision", intraday_decision_node)

    # 2. Define workflow entry (Evaluates Saturday / Eval flag before anything else)
    builder.set_conditional_entry_point(
        route_at_start,
        {
            "eval_node": "eval_node",
            "retrieve_stock_data": "retrieve_stock_data",
        },
    )

    # Eval node leads straight to END
    builder.add_edge("eval_node", END)

    # Normal market workflow
    builder.add_edge("retrieve_stock_data", "calculate_indicators")

    # Smart Cadence Conditional Router (Intraday via Skill Router, or EOD)
    builder.add_conditional_edges(
        "calculate_indicators",
        route_after_calculation,
        {
            "skill_router": "skill_router",
            "eod_decision": "eod_decision",
        },
    )

    # Skill Router feeds selected skill + why_cause directly into Intraday Decision Node
    builder.add_edge("skill_router", "intraday_decision")

    # Terminal transitions
    builder.add_edge("eod_decision", END)
    builder.add_edge("intraday_decision", END)

    if checkpointer:
        return builder.compile(checkpointer=checkpointer)
    return builder.compile()


# Compiled graph export for LangGraph Studio (`langgraph dev` manages persistence automatically)
graph = build_trading_agent_graph()


# =====================================================================
# 4. Outside Time & Execution Helpers
# =====================================================================

def is_current_time_in_trading_zone() -> bool:
    """
    Checks if current IST time is within Indian equity trading hours:
    Monday to Friday, 09:15 AM to 03:30 PM IST.
    """
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(tz_ist)

    # Weekend check (5 = Saturday, 6 = Sunday)
    if now_ist.weekday() >= 5:
        return False

    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    return market_open <= now_ist <= market_close


# =====================================================================
# 5. Execution Helpers & Formatted Outputs
# =====================================================================

def execute_agent_cycle(app, state: AgentState, config: Any = None) -> AgentState:
    """
    Executes a single pass through the LangGraph workflow and prints formatted logs.
    Supports persistent thread config for PostgresSaver long-term memory.
    """
    final_state = app.invoke(state, config=config) if config else app.invoke(state)

    if final_state.get("eval_active"):
        session_mode = "WEEKLY EVAL"
    elif final_state.get("trade_active"):
        session_mode = "INTRADAY"
    else:
        session_mode = "EOD/MACRO"

    with _summary_print_lock:
        print("\n================ CYCLE EXECUTION SUMMARY ================")
        print(f"Stock: {final_state.get('ticker')}")
        print(f"Session Mode: {session_mode}")

        # Output Tier 1 (If executed)
        if final_state.get("year_analysis"):
            print("\n--- Tier 1: Year Macro Structural Analysis (GPT-6.1 Sol) ---")
            record = final_state["year_analysis"][-1]
            analysis = record.get("analysis", record)
            print(f"Stock: {record.get('stock_name')}")
            print(f"Secular Stage: {analysis.get('secular_stage')}")
            print(f"Range Location: {analysis.get('range_location_pct')}%")
            levels = analysis.get("macro_structural_levels", {})
            print(f"Trend Regime: {levels.get('trend_regime')}")
            print(f"52W High / Low: {levels.get('secular_ceiling_52w_high')} / {levels.get('secular_floor_52w_low')}")

        # Output Tier 2 (If executed)
        if final_state.get("eod_analysis"):
            print("\n--- Tier 2: EOD Tactical Context & Tomorrow Plan (GPT-6.1 Terra) ---")
            record = final_state["eod_analysis"][-1]
            analysis = record.get("analysis", record)
            candle = analysis.get("candle_evaluation", {})
            print(f"Stock: {record.get('stock_name')}")
            print(f"Candle Color / Type: {candle.get('candle_color')} / {candle.get('candle_type')}")
            print(f"Volume Status: {candle.get('rvol_status')}")
            plan = analysis.get("tomorrow_plan", {})
            print(f">> TOMORROW ACTION POSTURE: {plan.get('posture')}")
            print(f">> TRIGGER PRICE: {plan.get('trigger_threshold')}")
            print(f">> TRIGGER CONDITION: {plan.get('trigger_condition')}")
            print(f">> INVALIDATION PRICE: {plan.get('invalidation_price')}")

        # Output Tier 3 (If executed)
        if final_state.get("intraday_decision"):
            print("\n--- Tier 3: Intraday Execution Decision (GPT-6.1 Terra) ---")
            record = final_state["intraday_decision"][-1]
            decision = record.get("decision", record)
            params = decision.get("execution_parameters", {})
            print(f"Stock: {record.get('stock_name')} | Timestamp: {record.get('timestamp')}")
            if record.get("selected_skill"):
                print(f">> SELECTED SKILL: {record.get('selected_skill')}")
            if record.get("skill_router_why"):
                print(f">> ROUTER WHY: {record.get('skill_router_why')}")
            print(f">> TRADE ID: {record.get('trade_id')}")
            print(f">> TRADE COMPLETE: {record.get('trade_complete')}")
            if record.get("trade_details"):
                print(f">> TRADE DETAILS: {json.dumps(record.get('trade_details'), indent=2)}")
            print(f">> EXECUTION COMMAND: {decision.get('execution_decision')}")
            print(f">> CONFIDENCE SCORE: {decision.get('confidence_score')}")
            print(f">> SETUP ARCHETYPE: {decision.get('setup_classification')}")
            print(f">> ORDER TYPE: {params.get('order_type')} @ ₹{params.get('target_entry_price')}")
            print(f">> HARD STOP-LOSS: ₹{params.get('hard_stop_loss')} | TARGET: ₹{params.get('take_profit_target')} (RR: {params.get('risk_reward_ratio')})")
            print(f">> RATIONALE: {decision.get('rationale_code')}")

        # Output Eval (If executed)
        if final_state.get("weekly_eval"):
            print("\n--- Weekly Saturday Performance Evaluation & Trajectory Critic ---")
            record = final_state["weekly_eval"][-1]
            metrics = record.get("metrics", {})
            critic = record.get("critic", {})
            print(f"Stock: {record.get('stock_name')} | Audit Date: {record.get('eval_date')} | Timestamp: {record.get('timestamp')}")
            print(f">> TOTAL TRADES EVALUATED: {metrics.get('total_trades')}")
            print(f">> WIN RATE: {metrics.get('win_rate')}% ({metrics.get('winning_trades')} Wins / {metrics.get('losing_trades')} Losses)")
            print(f">> GROSS PROFIT: ₹{metrics.get('total_gross_profit')} | GROSS LOSS: ₹{metrics.get('total_gross_loss')}")
            print(f">> PROFIT FACTOR: {metrics.get('profit_factor')} ({critic.get('trajectory_status')})")
            print(f">> NET PnL: ₹{metrics.get('net_pnl')}")
            print(f">> WEEKLY CRITIC: {critic.get('weekly_critic')}")
            rules = critic.get("derived_rules_for_next_week", [])
            if rules:
                print(">> DERIVED RULES FOR NEXT WEEK:")
                for r in rules:
                    print(f"   * {r}")

    return final_state


def run_batch_cycle(
    app,
    tickers: List[str],
    trade_active: bool,
    eval_active: bool,
    max_workers: int = 4,
) -> Dict[str, Optional[AgentState]]:
    """
    Executes one cycle across one or more stock tickers using isolated per-stock
    AgentState and unique thread_id ('trade_stream_<TICKER>').
    Uses ThreadPoolExecutor for parallel I/O when multiple tickers are supplied,
    sharing a single compiled LangGraph app and PostgreSQL ConnectionPool.
    """
    def _run_one(ticker: str) -> AgentState:
        ticker_state: AgentState = {
            "ticker": ticker,
            "trade_active": bool(trade_active),
            "eval_active": bool(eval_active),
        }
        thread_config = {"configurable": {"thread_id": f"trade_stream_{ticker}"}}
        return execute_agent_cycle(app, ticker_state, config=thread_config)

    results: Dict[str, Optional[AgentState]] = {}

    # Fast path for single ticker (zero thread-pool overhead)
    if len(tickers) == 1:
        ticker = tickers[0]
        try:
            results[ticker] = _run_one(ticker)
        except Exception as err:
            print(f"\n[Runner Error] '{ticker}' cycle failed: {err}")
            results[ticker] = None
        return results

    worker_count = max(1, min(max_workers, len(tickers)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {executor.submit(_run_one, t): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                results[ticker] = future.result()
            except Exception as err:
                with _summary_print_lock:
                    print(f"\n[Parallel Runner Error] '{ticker}' cycle failed: {err}")
                results[ticker] = None

    return results


def is_saturday_today() -> bool:
    """
    Checks if today is Saturday in Indian Standard Time (IST).
    """
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    return datetime.now(tz_ist).weekday() == 5  # 5 = Saturday


def get_seconds_until_next_15m() -> int:
    """
    Computes exact seconds until the next 15-minute candle closing (:00, :15, :30, :45)
    with a 5-second buffer for market data completion.
    """
    now = datetime.now()
    minutes_left = 15 - (now.minute % 15)
    seconds_left = (minutes_left * 60) - now.second + 5
    return max(10, seconds_left)


# =====================================================================
# 6. Execution Runner (CLI Parser & Autonomous Loop)
# =====================================================================

if __name__ == "__main__":
    import argparse
    import time

    # Build clean CLI parser with multi-ticker support, --live, --eod, --eval, and --workers
    parser = argparse.ArgumentParser(
        description="Autonomous Self-Learning Trading Agent System",
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        default=[],
        help="One or more stock ticker symbols (defaults to WATCHLIST env var, then RELIANCE.NS)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run Intraday 15-minute loop",
    )
    parser.add_argument(
        "--eod",
        action="store_true",
        help="Run EOD analysis",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run Weekly Performance Evaluation Node (Saturday Audit)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Max parallel worker threads when running multiple tickers (default: 4)",
    )

    cli_args = parser.parse_args()
    raw_tickers = cli_args.tickers
    if not raw_tickers:
        watchlist_env = os.getenv("WATCHLIST", "").strip().strip('"').strip("'")
        if watchlist_env:
            raw_tickers = [t.strip() for t in watchlist_env.split(",") if t.strip()]
    tickers_to_run = list(dict.fromkeys(t.strip().upper() for t in raw_tickers if t.strip()))
    if not tickers_to_run:
        tickers_to_run = ["RELIANCE.NS"]
    max_workers = max(1, cli_args.workers)
    tickers_label = ", ".join(tickers_to_run)

    # Determine execution mode: CLI flags take priority, otherwise auto-check
    if cli_args.eval:
        eval_active_mode = True
        trade_active_mode = False
        print(f"[CLI Parser] Mode: --eval (Weekly Saturday Evaluation Mode) | Tickers: [{tickers_label}]")
    elif cli_args.live:
        eval_active_mode = False
        trade_active_mode = True
        print(f"[CLI Parser] Mode: --live (Intraday Mode) | Tickers: [{tickers_label}]")
    elif cli_args.eod:
        eval_active_mode = False
        trade_active_mode = False
        print(f"[CLI Parser] Mode: --eod (EOD Mode) | Tickers: [{tickers_label}]")
    else:
        # Autonomous cadence detection: Check Saturday first, then trading hours
        if is_saturday_today():
            eval_active_mode = True
            trade_active_mode = False
            print(f"[CLI Parser] Auto-check: Today is Saturday! Triggering Weekly Saturday Evaluation Mode | Tickers: [{tickers_label}]")
        else:
            eval_active_mode = False
            trade_active_mode = is_current_time_in_trading_zone()
            tz_ist = timezone(timedelta(hours=5, minutes=30))
            now_ist_str = datetime.now(tz_ist).strftime("%Y-%m-%d %H:%M:%S IST")
            print(f"[CLI Parser] Auto-check ({now_ist_str}): Active Trading Zone = {trade_active_mode} | Tickers: [{tickers_label}]")

    # 0. Initialize Redis Skill Cache (preloads all skills/*.md as KV pairs before any cycle runs)
    try:
        init_skill_cache()
    except Exception as cache_err:
        print(f"[Skill Cache Warning] Skill cache initialization skipped: {cache_err}")

    # 1. Compile LangGraph workflow with shared thread-safe PostgreSQL ConnectionPool checkpointer
    checkpointer = None
    pool = None
    try:
        pool_size = max(10, min(max_workers, len(tickers_to_run)) * 2)
        pool = get_postgres_connection_pool(max_size=pool_size)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        print(f"[PostgreSQL Memory] Shared ConnectionPool (max_size={pool_size}) established on '{POSTGRES_DB_URI}'.")
    except Exception as db_err:
        print(f"[PostgreSQL Memory Warning] Could not connect to PostgreSQL: {db_err}")
        print("[PostgreSQL Memory Warning] Falling back to ephemeral in-memory state.")
        checkpointer = None

    app = build_trading_agent_graph(checkpointer=checkpointer)

    # =========================================================================
    # CASE A: WEEKLY EVALUATION MODE (Saturday or --eval flag)
    # =========================================================================
    if eval_active_mode:
        print(f"\n=== Executing Weekly Saturday Evaluation for [{tickers_label}] ===")
        run_batch_cycle(
            app,
            tickers_to_run,
            trade_active=False,
            eval_active=True,
            max_workers=max_workers,
        )
        print("\n[Runner] Weekly Saturday Evaluation execution finished.")
        if pool:
            pool.close()

    # =========================================================================
    # CASE B: EOD MODE (Market closed or --eod flag)
    # =========================================================================
    elif not trade_active_mode:
        print(f"\n=== Executing EOD Analysis for [{tickers_label}] ===")
        run_batch_cycle(
            app,
            tickers_to_run,
            trade_active=False,
            eval_active=False,
            max_workers=max_workers,
        )
        print("\n[Runner] EOD execution finished.")
        if pool:
            pool.close()

    # =========================================================================
    # CASE C: LIVE INTRADAY MODE (Market active or --live flag)
    # =========================================================================
    else:
        print(f"\n=== Starting 15-Minute Intraday Loop for [{tickers_label}] (workers={min(max_workers, len(tickers_to_run))}) ===")
        print("Press Ctrl+C to stop.\n")

        cycle_count = 1
        try:
            while True:
                tz_ist = timezone(timedelta(hours=5, minutes=30))
                now_ist = datetime.now(tz_ist)
                print(f"\n--- [Cycle #{cycle_count}] Triggered at {now_ist.strftime('%H:%M:%S IST')} for [{tickers_label}] ---")

                # Run Intraday pass across all tickers with per-ticker exception resilience
                run_batch_cycle(
                    app,
                    tickers_to_run,
                    trade_active=True,
                    eval_active=False,
                    max_workers=max_workers,
                )

                # Re-check IST clock after batch finishes to detect market close (15:30 IST)
                after_ist = datetime.now(tz_ist)
                market_close_time = after_ist.replace(hour=15, minute=30, second=0, microsecond=0)
                if after_ist >= market_close_time:
                    print(f"\n[Autonomous Loop] Market closed (15:30 IST reached).")
                    print(f"[Autonomous Loop] Triggering final EOD Tactical Analysis for [{tickers_label}]...")
                    run_batch_cycle(
                        app,
                        tickers_to_run,
                        trade_active=False,
                        eval_active=False,
                        max_workers=max_workers,
                    )
                    print("[Autonomous Loop] EOD Analysis generated for all tickers. Day complete. Exiting loop.")
                    break

                # Sleep until the next 15-minute candle
                sleep_sec = get_seconds_until_next_15m()
                mins = sleep_sec // 60
                secs = sleep_sec % 60
                print(f"\n>> Next 15-min candle evaluation in {mins}m {secs}s (Sleeping...).")
                time.sleep(sleep_sec)
                cycle_count += 1

        except KeyboardInterrupt:
            print("\n[Runner] Stopped by user (Ctrl+C).")
        finally:
            if pool:
                pool.close()

