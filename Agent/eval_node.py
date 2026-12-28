import json
import os
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from llm_utils import get_openai_client

load_dotenv()


# =====================================================================
# 1. Pydantic Output Schemas for Weekly Evaluation & Trajectory Critic
# =====================================================================

class WeeklyCriticOutput(BaseModel):
    trajectory_status: Literal["PROFITABLE_TRAJECTORY", "MARGINAL_TRAJECTORY", "LOSING_TRAJECTORY"] = Field(
        description="Whether the agent is on a profitable trajectory based on Profit Factor > 1.0"
    )
    weekly_critic: str = Field(
        description="Deep holistic assessment of the week's trades, execution discipline, and recurring patterns"
    )
    derived_rules_for_next_week: List[str] = Field(
        description="List of 2-3 actionable, concrete rule adjustments for next week's trading prompts"
    )


# =====================================================================
# 2. LLM Handler for Weekly Critic
# =====================================================================

def generate_weekly_critic_with_llm(
    ticker: str,
    metrics: Dict[str, Any],
    completed_trades: List[Dict[str, Any]],
) -> WeeklyCriticOutput:
    """
    Executes Weekly Critic analysis using LLM (GPT-6.1 Terra).
    Analyzes trajectory, win rate, and profit factor across weekly trades.
    """
    client = get_openai_client()

    system_prompt = """
You are the Weekly Performance Evaluation & Reflexion Critic for an Autonomous Trading Agent.
Every Saturday, your role is to conduct a holistic audit of the agent's completed trades for the week.

CORE EVALUATION BENCHMARKS:
1. Win Rate = (Winning Trades / Total Trades) * 100
2. Profit Factor = Total Gross Profit / Total Gross Loss
   * Profit Factor > 1.0 indicates the agent is on a PROFITABLE trajectory.
   * Profit Factor < 1.0 indicates capital loss and recurring execution errors.
3. Trajectory & Reflexion:
   * Evaluate whether losses were controlled with strict 2*ATR stop-losses.
   * Assess whether winning trades allowed profits to run to 4*ATR targets.
   * Identify any recurring errors (e.g., chasing below 20 EMA, entering on low volume).
   * Derive actionable, constructive rules for next week's trading session.
"""

    trades_summary_str = json.dumps(completed_trades, indent=2) if completed_trades else "No completed trades this week."

    user_payload = f"""
STOCK TICKER: {ticker}
AUDIT DATE: {datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime('%Y-%m-%d %H:%M:%S IST')}

WEEKLY QUANTITATIVE PERFORMANCE METRICS:
- Total Trades: {metrics.get('total_trades')}
- Winning Trades: {metrics.get('winning_trades')}
- Losing Trades: {metrics.get('losing_trades')}
- Win Rate: {metrics.get('win_rate')}%
- Total Gross Profit: ₹{metrics.get('total_gross_profit')}
- Total Gross Loss: ₹{metrics.get('total_gross_loss')}
- Profit Factor: {metrics.get('profit_factor')} ({'PROFITABLE TRAJECTORY' if metrics.get('profit_factor') >= 1.0 else 'LOSING TRAJECTORY'})
- Net Realized PnL: ₹{metrics.get('net_pnl')}

COMPLETED TRADES LOG FOR THE WEEK:
{trades_summary_str}

Provide a deep, constructive weekly evaluation and actionable rules for next week.
"""

    tier3_model = os.getenv("TIER3_INTRADAY_MODEL", "gpt-6.1-terra").strip()
    response = client.beta.chat.completions.parse(
        model=tier3_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        response_format=WeeklyCriticOutput,
    )
    return response.choices[0].message.parsed


# =====================================================================
# 3. LangGraph Node for Weekly Evaluation (Saturday Audit)
# =====================================================================

def eval_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Eval Node: Executes Weekly Saturday Performance Evaluation.
    Calculates:
      1. Win Rate = (winning trades / total trades) * 100
      2. Profit Factor = total gross profit / total gross loss (> 1.0 = profitable trajectory)
      3. Weekly Critic and derived lessons for self-correction.
    """
    ticker = state.get("ticker", "RELIANCE.NS")
    tz_ist = timezone(timedelta(hours=5, minutes=30))
    now_ist = datetime.now(tz_ist)
    today_str = now_ist.strftime("%Y-%m-%d")
    timestamp_str = now_ist.strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n[Eval Node] Initiating Weekly Saturday Evaluation for '{ticker}'...")

    # Extract all completed trades from intraday decisions
    all_decisions = state.get("intraday_decision", [])
    completed_trades = []

    for rec in all_decisions:
        # Check if record has completed trade details
        details = rec.get("trade_details", {})
        if rec.get("trade_complete") and details.get("selling_details"):
            completed_trades.append({
                "trade_id": rec.get("trade_id"),
                "timestamp": rec.get("timestamp"),
                "buying_details": details.get("buying_details", {}),
                "selling_details": details.get("selling_details", {}),
                "result": details.get("result", "UNKNOWN"),
                "pnl_amount": details.get("pnl_amount", 0.0),
                "pnl_percentage": details.get("pnl_percentage", 0.0),
                "rationale": rec.get("decision", {}).get("rationale_code", ""),
            })

    total_trades = len(completed_trades)
    winning_trades = sum(1 for t in completed_trades if t.get("result") == "PROFIT" or t.get("pnl_amount", 0) > 0)
    losing_trades = sum(1 for t in completed_trades if t.get("result") == "LOSS" or t.get("pnl_amount", 0) < 0)

    # 1. Win Rate Calculation
    if total_trades > 0:
        win_rate = round((winning_trades / total_trades) * 100, 2)
    else:
        win_rate = 0.0

    # 2. Profit Factor Calculation
    gross_profit = round(sum(t.get("pnl_amount", 0) for t in completed_trades if t.get("pnl_amount", 0) > 0), 2)
    gross_loss = round(sum(abs(t.get("pnl_amount", 0)) for t in completed_trades if t.get("pnl_amount", 0) < 0), 2)

    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0 and gross_loss == 0:
        profit_factor = round(gross_profit, 2)
    else:
        profit_factor = 1.0

    net_pnl = round(gross_profit - gross_loss, 2)

    metrics = {
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "win_rate": win_rate,
        "total_gross_profit": gross_profit,
        "total_gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "net_pnl": net_pnl,
    }

    print(f"[Eval Node] Quantitative Metrics Calculated:")
    print(f"  * Total Completed Trades: {total_trades}")
    print(f"  * Win Rate: {win_rate}% ({winning_trades} Wins / {losing_trades} Losses)")
    print(f"  * Gross Profit: ₹{gross_profit} | Gross Loss: ₹{gross_loss}")
    print(f"  * Profit Factor: {profit_factor} ({'Profitable Trajectory (> 1.0)' if profit_factor >= 1.0 else 'Losing Trajectory (< 1.0)'})")
    print(f"  * Net PnL: ₹{net_pnl}")

    # 3. Generate Weekly Holistic Critic via LLM
    print(f"[Eval Node] Generating Weekly Critic & Reflexion via LLM (GPT-6.1 Terra)...")
    critic_obj = generate_weekly_critic_with_llm(ticker, metrics, completed_trades)
    critic_dict = critic_obj.model_dump()

    eval_record = {
        "stock_name": ticker,
        "eval_date": today_str,
        "timestamp": timestamp_str,
        "metrics": metrics,
        "critic": critic_dict,
        "trades_evaluated_count": total_trades,
    }

    weekly_eval_list = list(state.get("weekly_eval", []))
    weekly_eval_list.append(eval_record)

    print(f"[Eval Node] Trajectory Status: {critic_obj.trajectory_status}")
    print(f"[Eval Node] Weekly Critic: {critic_obj.weekly_critic}")
    print(f"[Eval Node] Derived Rules for Next Week: {critic_obj.derived_rules_for_next_week}")

    return {"weekly_eval": weekly_eval_list}
