import json
import os
import uuid
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from llm_utils import get_openai_client, load_skill_prompt
from skill_cache import get_skill_from_cache

load_dotenv()

BASE_INTRADAY_SKILL = "skill_3_execution_decision_engine.md"

# Position Scaling Guardrails (Prevents over-leveraging during open-trade scale-ins)
MAX_POSITION_CAPITAL = 50000.0  # Max ₹50,000 total invested capital per open trade
MAX_BUY_TRANCHES = 3            # Max 3 buy tranches per trade (1 initial + up to 2 scale-ins)


def _compute_buy_quantity(live_price: float, sl_price: Optional[float]) -> int:
    """
    Professional Position Sizing: Risk Budget = ₹1,000 (1% of ₹100,000 capital).
    Falls back to ₹50,000 notional sizing if stop-loss distance is <= 0.5.
    """
    sl_distance = abs(live_price - sl_price) if sl_price and sl_price > 0 else 0.0
    if sl_distance > 0.5:
        return max(1, int(1000.0 / sl_distance))
    return max(1, int(50000.0 / live_price)) if live_price > 0 else 1


# =====================================================================
# 1. Pydantic Output Schemas (Tier 3: Intraday Execution Decision Engine)
# =====================================================================

class ExecutionParameters(BaseModel):
    order_type: Literal["MARKET", "LIMIT"]
    target_entry_price: float = Field(description="Trigger price or current live market price for entry")
    hard_stop_loss: float = Field(description="Mandatory stop loss price (Entry - 2 * ATR14)")
    take_profit_target: float = Field(description="Minimum take profit target (Entry + 4 * ATR14)")
    risk_reward_ratio: str = Field(description="Calculated Risk to Reward ratio string (e.g. 1:2)")


class IntradayDecisionOutput(BaseModel):
    execution_decision: Literal["BUY", "SELL", "WAIT", "HOLD"] = Field(
        description="Definitive unhedged trade command matching Gates 1, 2, 3"
    )
    confidence_score: float = Field(description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0)
    setup_classification: Literal[
        "ARCHETYPE_A_CEILING_BATTLE",
        "ARCHETYPE_B_INSTITUTIONAL_BREAKOUT",
        "ARCHETYPE_C_TRAP_BREAKDOWN",
        "ARCHETYPE_D_RETAIL_DRIFT",
        "CUSTOM_SETUP",
    ]
    execution_parameters: ExecutionParameters
    rationale_code: str = Field(
        description="Dense, single-sentence justification citing Price vs 20 EMA, RVOL multiple, and ATR boundaries"
    )


# =====================================================================
# 2. LLM Handler for Intraday Execution Analysis
# =====================================================================

def build_fused_intraday_system_prompt(
    selected_skill: Optional[str] = None,
    skill_router_why: Optional[str] = None,
) -> str:
    """
    Fetches the router-selected skill content from Redis cache (`get_skill_from_cache`)
    and fuses it with the base intraday execution prompt.
    Falls back cleanly to BASE_INTRADAY_SKILL if the selected skill cannot be loaded.
    """
    chosen_skill = (selected_skill or BASE_INTRADAY_SKILL).strip()
    base_content = get_skill_from_cache(BASE_INTRADAY_SKILL)

    if chosen_skill == BASE_INTRADAY_SKILL:
        return base_content

    try:
        routed_content = get_skill_from_cache(chosen_skill)
    except Exception as err:
        print(f"[Intraday Prompt Fusion Warning] Could not load '{chosen_skill}' from cache ({err}); using base skill.")
        return base_content

    why_block = f"\n**Router Context (Why this skill was selected):** {skill_router_why}\n" if skill_router_why else ""
    return (
        f"{base_content}\n\n"
        f"---\n\n"
        f"# ACTIVE ROUTED REGIME SKILL (`{chosen_skill}`)\n"
        f"{why_block}\n"
        f"{routed_content}\n\n"
        f"CONTEXTUAL LENS: Use the Active Routed Regime Skill above as a guiding reference perspective "
        f"alongside your own analytical judgment (not as a rigid binary checklist)."
    )


def analyze_intraday_execution_with_llm(
    intraday_data: Dict[str, Any],
    yesterday_eod_plan: str,
    active_position_context: Optional[Dict[str, Any]] = None,
    weekly_reflexion_context: Optional[Dict[str, Any]] = None,
    selected_skill: Optional[str] = None,
    skill_router_why: Optional[str] = None,
) -> IntradayDecisionOutput:
    """
    Executes Tier 3 Intraday Execution Decision Engine via LLM.
    Fetches the router-selected skill from Redis cache, fuses it into the system prompt,
    and applies self-learning Reflexion guardrails from Saturday Eval Node.
    """
    system_prompt = build_fused_intraday_system_prompt(
        selected_skill=selected_skill,
        skill_router_why=skill_router_why,
    )
    client = get_openai_client()

    ticker = intraday_data.get("stock", intraday_data.get("ticker", "UNKNOWN"))

    # Format weekly reflexions & derived rules for prompt injection
    if weekly_reflexion_context:
        rules = weekly_reflexion_context.get("derived_rules_for_next_week", [])
        critic = weekly_reflexion_context.get("weekly_critic", "")
        trajectory = weekly_reflexion_context.get("trajectory_status", "PROFITABLE_TRAJECTORY")
        rules_text = "\n".join(f"  * {r}" for r in rules) if rules else "  * No specific rules derived."
        reflexion_text = f"""TRAJECTORY STATUS: {trajectory}
WEEKLY CRITIC SUMMARY: {critic}
MANDATORY REFLEXION GUARDRAILS & DERIVED RULES (DO NOT REPEAT PAST MISTAKES):
{rules_text}"""
    else:
        reflexion_text = "None (First session execution or no Saturday audit available. Rely strictly on base risk gates)."

    user_payload_dict = {
        "timestamp": intraday_data.get("timestamp"),
        "stock": ticker,
        "trigger_event": intraday_data.get("trigger_event", "15-minute candle trigger check"),
        "live_price": intraday_data.get("live_price"),
        "today_open": intraday_data.get("today_open"),
        "candle_15m": intraday_data.get("candle_15m", {}),
        "ema_20": intraday_data.get("ema_20"),
        "vwap": intraday_data.get("vwap"),
        "is_above_vwap": intraday_data.get("is_above_vwap"),
        "market_benchmark": intraday_data.get("market_benchmark", {}),
        "projected_rvol": intraday_data.get("projected_rvol"),
        "atr_14": intraday_data.get("atr_14"),
        "is_green_candle": intraday_data.get("is_green_candle", True),
        "yesterday_eod_plan": yesterday_eod_plan,
        "current_open_position": active_position_context if active_position_context else "None (Flat). Evaluate for BUY entry or WAIT.",
        "weekly_reflexion_rules": reflexion_text,
        "current_candle_timeframe": "15m",
    }

    user_payload_str = f"""
EVALUATE THIS COMPLETED 15-MINUTE INTRADAY CANDLE SNAPSHOT USING SKILL 3 GUIDELINES & YOUR OWN TRADING REASONING:
{json.dumps(user_payload_dict, indent=2)}

DIRECTIVE:
1. Evaluate the setup holistically (Price vs 20 EMA, Intraday VWAP, Nifty 50 Market Benchmark trend, candle action, RVOL, EOD plan, and ATR risk-reward). You have freedom to authorize a BUY when key bullish conditions are partially/convincingly met—all conditions do NOT need to be 100% simultaneously true in an uncertain market.
2. Ignore any missing Tier 1 Macro or 50 EMA references (never block a trade due to their absence).
3. OBLIGATORY REFLEXION SELF-LEARNING: Respect 'weekly_reflexion_rules' derived from past audits to prevent recurring errors.
4. Issue a decisive BUY, SELL, WAIT, or HOLD command with clear ATR-based risk boundaries.
"""

    tier3_model = os.getenv("TIER3_INTRADAY_MODEL", "gpt-6.1-terra").strip()
    response = client.beta.chat.completions.parse(
        model=tier3_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload_str},
        ],
        response_format=IntradayDecisionOutput,
    )
    return response.choices[0].message.parsed


# =====================================================================
# 3. LangGraph Node for Intraday Execution Decision Engine
# =====================================================================

def intraday_decision_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tier 3 Node: Executes 15-Minute Intraday Execution Decision Engine when market is active (trade_active == True).
    Evaluates live 15m candle against yesterday's EOD plan and Skill 3 Hard Execution Gates.
    Manages Trade Lifecycle:
      - Unique UUID generated on fresh BUY when trade_complete is True.
      - Trade ID maintained during HOLD/WAIT.
      - Sets trade_complete to True on SELL and stores selling details.
    """
    ticker = state.get("ticker", "RELIANCE.NS")
    intraday_data = state.get("intraday_stock_data", {})
    if not intraday_data:
        raise ValueError("AgentState does not have 'intraday_stock_data'! Run calculation_node first.")

    # 1. Inspect previous trade status before invoking LLM
    previous_decisions = [r for r in state.get("intraday_decision", []) if r.get("stock_name") == ticker]
    last_trade_record = previous_decisions[-1] if previous_decisions else {}

    prev_trade_complete = last_trade_record.get("trade_complete", True)
    prev_trade_id = last_trade_record.get("trade_id")
    prev_trade_details = last_trade_record.get("trade_details", {})

    # Extract yesterday's EOD tactical plan ONLY if recent (within last 4 days) to ignore stale plans
    eod_list = state.get("eod_analysis", [])
    yesterday_eod_plan = "No recent EOD plan available. Rely on real-time 15m Price, 20 EMA, VWAP, Nifty 50, RVOL, and 15m ATR."
    if eod_list:
        matching_eod = [r for r in eod_list if r.get("stock_name") == ticker]
        if matching_eod:
            latest_eod_an = matching_eod[-1].get("analysis", {})
            eod_ts_str = str(latest_eod_an.get("eod_timestamp", ""))[:10]
            curr_ts_str = str(intraday_data.get("timestamp", ""))[:10]
            is_recent = True
            if eod_ts_str and curr_ts_str:
                try:
                    from datetime import datetime
                    age_days = (datetime.strptime(curr_ts_str, "%Y-%m-%d") - datetime.strptime(eod_ts_str, "%Y-%m-%d")).days
                    is_recent = age_days <= 4
                except Exception:
                    is_recent = True
            if is_recent:
                plan = latest_eod_an.get("tomorrow_plan", {})
                yesterday_eod_plan = f"Posture: {plan.get('posture')}, Trigger: {plan.get('trigger_threshold')}, Rule: {plan.get('trigger_condition')}"

    print(f"\n[Intraday Decision Node] Evaluating 15m candle for {ticker} against Skill 3 Hard Gates...")

    # 2. Extract Reflexion guardrails from previous weekly_eval if available (Reflexion Loop)
    weekly_eval_list = state.get("weekly_eval", [])
    weekly_reflexion_context = None
    if weekly_eval_list:
        matching_eval = [e for e in weekly_eval_list if e.get("stock_name") == ticker]
        latest_eval = matching_eval[-1] if matching_eval else weekly_eval_list[-1]
        weekly_reflexion_context = latest_eval.get("critic", {})
        rule_count = len(weekly_reflexion_context.get("derived_rules_for_next_week", []))
        print(f"[Intraday Decision Node] Ingested Reflexion Guardrails (Audit Date: {latest_eval.get('eval_date')}): {rule_count} derived rules active.")

    # 3. Prepare position context for LLM
    active_position_context = None
    if not prev_trade_complete and prev_trade_id:
        open_buy_details = prev_trade_details.get("buying_details", {})
        current_tranches = len(open_buy_details.get("additions", [])) or (1 if open_buy_details else 0)
        current_invested = float(open_buy_details.get("invested_capital", 0.0) or 0.0)
        can_scale_in = (current_tranches < MAX_BUY_TRANCHES) and (current_invested < MAX_POSITION_CAPITAL)
        scale_in_note = (
            f"You may also issue BUY to scale-in/add to this same position if a high-conviction bullish setup appears "
            f"(Tranches used: {current_tranches}/{MAX_BUY_TRANCHES}, Invested: ₹{current_invested:.2f}/₹{MAX_POSITION_CAPITAL:.2f})."
            if can_scale_in
            else f"Position scaling cap reached ({current_tranches}/{MAX_BUY_TRANCHES} tranches, ₹{current_invested:.2f}/₹{MAX_POSITION_CAPITAL:.2f}); evaluate strictly for HOLD or SELL exit."
        )
        active_position_context = {
            "trade_id": prev_trade_id,
            "status": "OPEN",
            "buying_details": open_buy_details,
            "directive": f"You have an active open long position. Evaluate for HOLD, SELL exit, or scale-in BUY. {scale_in_note}",
        }
        print(f"[Intraday Decision Node] Active Position Detected (Trade ID: {prev_trade_id}). Evaluating for HOLD, SELL, or scale-in BUY.")
    else:
        print(f"[Intraday Decision Node] Position Status: Flat (trade_complete=True). Evaluating for BUY entry or WAIT.")

    # 4. Read router-selected skill from state (default to base skill if router was bypassed)
    selected_skill = state.get("selected_skill") or BASE_INTRADAY_SKILL
    skill_router_why = state.get("skill_router_why", "")
    print(f"[Intraday Decision Node] Fusing Redis-cached skill: '{selected_skill}'")

    # 5. Invoke LLM for execution decision (with fused skill + Reflexion Guardrails)
    decision_obj = analyze_intraday_execution_with_llm(
        intraday_data,
        yesterday_eod_plan,
        active_position_context=active_position_context,
        weekly_reflexion_context=weekly_reflexion_context,
        selected_skill=selected_skill,
        skill_router_why=skill_router_why,
    )
    if hasattr(decision_obj, "model_dump"):
        decision_dict = decision_obj.model_dump()
        command = decision_obj.execution_decision
    elif isinstance(decision_obj, dict):
        decision_dict = decision_obj
        command = decision_dict.get("execution_decision")
    else:
        decision_dict = dict(decision_obj)
        command = getattr(decision_obj, "execution_decision", "WAIT")

    # 4. Manage Trade Lifecycle (Python side: trade_id, trade_complete, trade_details)
    exec_params = decision_dict.get("execution_parameters", {})
    live_price = intraday_data.get("live_price", exec_params.get("target_entry_price"))
    timestamp = intraday_data.get("timestamp")

    current_trade_id = prev_trade_id
    trade_complete = prev_trade_complete
    trade_details = dict(prev_trade_details)

    if command == "BUY":
        sl_price = exec_params.get("hard_stop_loss")

        # CASE 1: Fresh position when previous trade is complete
        if prev_trade_complete:
            current_trade_id = str(uuid.uuid4())
            trade_complete = False

            quantity = _compute_buy_quantity(live_price, sl_price)
            # Respect max position capital cap on initial buy too
            if live_price > 0 and (live_price * quantity) > MAX_POSITION_CAPITAL:
                quantity = max(1, int(MAX_POSITION_CAPITAL / live_price))
            invested_capital = round(live_price * quantity, 2)

            initial_tranche = {
                "price": live_price,
                "quantity": quantity,
                "invested_capital": invested_capital,
                "timestamp": timestamp,
            }

            trade_details = {
                "buying_details": {
                    "price": live_price,
                    "quantity": quantity,
                    "invested_capital": invested_capital,
                    "timestamp": timestamp,
                    "last_added_timestamp": timestamp,
                    "additions": [initial_tranche],
                    "order_type": exec_params.get("order_type", "MARKET"),
                    "hard_stop_loss": sl_price,
                    "take_profit_target": exec_params.get("take_profit_target"),
                    "risk_reward_ratio": exec_params.get("risk_reward_ratio", "1:2"),
                },
                "result": "OPEN",
                "pnl_amount": 0.0,
                "pnl_percentage": 0.0,
            }
            print(f"[Trade Lifecycle] NEW Position Opened -> Trade ID: {current_trade_id} | Qty: {quantity} @ ₹{live_price} (Invested: ₹{invested_capital})")

        # CASE 2: Scale-in / Add to existing OPEN trade (same trade_id, weighted average price)
        else:
            trade_complete = False
            old_buy = dict(prev_trade_details.get("buying_details", {}))
            old_price = float(old_buy.get("price", live_price) or live_price)
            old_qty = int(old_buy.get("quantity", 0) or 0)
            old_invested = float(old_buy.get("invested_capital", round(old_price * old_qty, 2)) or 0.0)
            old_ts = old_buy.get("timestamp", timestamp)

            # Backward compatibility: seed additions list if older open trade didn't have it
            additions = list(old_buy.get("additions", []))
            if not additions and old_qty > 0:
                additions.append({
                    "price": old_price,
                    "quantity": old_qty,
                    "invested_capital": round(old_invested, 2),
                    "timestamp": old_ts,
                })

            remaining_budget = round(MAX_POSITION_CAPITAL - old_invested, 2)
            if len(additions) >= MAX_BUY_TRANCHES:
                print(f"[Trade Lifecycle] Scale-In Skipped -> Max tranches ({MAX_BUY_TRANCHES}) reached for Trade ID: {current_trade_id}.")
            elif live_price <= 0 or remaining_budget < live_price:
                print(f"[Trade Lifecycle] Scale-In Skipped -> Max capital (₹{MAX_POSITION_CAPITAL}) reached for Trade ID: {current_trade_id}.")
            else:
                add_qty = _compute_buy_quantity(live_price, sl_price)
                max_affordable_qty = int(remaining_budget / live_price)
                add_qty = min(add_qty, max_affordable_qty)

                if add_qty >= 1:
                    add_invested = round(live_price * add_qty, 2)
                    new_qty = old_qty + add_qty
                    new_invested = round(old_invested + add_invested, 2)
                    new_avg_price = round(new_invested / new_qty, 2)

                    additions.append({
                        "price": live_price,
                        "quantity": add_qty,
                        "invested_capital": add_invested,
                        "timestamp": timestamp,
                    })

                    # Trail SL upward only (never loosen stop-loss)
                    old_sl = old_buy.get("hard_stop_loss")
                    if old_sl is not None and sl_price is not None:
                        updated_sl = max(float(old_sl), float(sl_price))
                    else:
                        updated_sl = sl_price if sl_price is not None else old_sl

                    updated_tp = exec_params.get("take_profit_target") or old_buy.get("take_profit_target")

                    trade_details = dict(prev_trade_details)
                    trade_details["buying_details"] = {
                        "price": new_avg_price,
                        "quantity": new_qty,
                        "invested_capital": new_invested,
                        "timestamp": old_ts,
                        "last_added_timestamp": timestamp,
                        "additions": additions,
                        "order_type": exec_params.get("order_type", old_buy.get("order_type", "MARKET")),
                        "hard_stop_loss": updated_sl,
                        "take_profit_target": updated_tp,
                        "risk_reward_ratio": exec_params.get("risk_reward_ratio", old_buy.get("risk_reward_ratio", "1:2")),
                    }
                    print(
                        f"[Trade Lifecycle] Position SCALED-IN (Tranche #{len(additions)}/{MAX_BUY_TRANCHES}) -> "
                        f"Trade ID: {current_trade_id} | +{add_qty} @ ₹{live_price} | "
                        f"New Total Qty: {new_qty} @ Avg ₹{new_avg_price} (Invested: ₹{new_invested}) | SL: ₹{updated_sl}"
                    )

    elif command == "SELL":
        # Exit current position and complete trade
        if not prev_trade_complete and prev_trade_id:
            trade_complete = True
            quantity = trade_details.get("buying_details", {}).get("quantity", 1)
            realized_proceeds = round(live_price * quantity, 2)

            trade_details["selling_details"] = {
                "price": live_price,
                "quantity": quantity,
                "realized_proceeds": realized_proceeds,
                "timestamp": timestamp,
                "order_type": exec_params.get("order_type", "MARKET"),
                "exit_reason": decision_dict.get("rationale_code", "Exit gate triggered."),
            }

            # Manually calculate Result (PROFIT/LOSS) and total quantity PnL upon trade completion
            buy_price = trade_details.get("buying_details", {}).get("price")
            sell_price = live_price
            if buy_price is not None and buy_price > 0 and sell_price is not None:
                pnl_per_share = round(sell_price - buy_price, 2)
                pnl_amount = round(pnl_per_share * quantity, 2)
                pnl_pct = round((pnl_per_share / buy_price) * 100, 2)
                if pnl_amount > 0:
                    result_status = "PROFIT"
                elif pnl_amount < 0:
                    result_status = "LOSS"
                else:
                    result_status = "BREAKEVEN"

                trade_details["result"] = result_status
                trade_details["pnl_amount"] = pnl_amount
                trade_details["pnl_percentage"] = pnl_pct
                print(f"[Trade Lifecycle] Trade Completed -> Result: {result_status} | PnL: ₹{pnl_amount} ({pnl_pct}%) [Qty: {quantity}]")
            else:
                trade_details["result"] = "COMPLETED"
                trade_details["pnl_amount"] = 0.0
                trade_details["pnl_percentage"] = 0.0

            print(f"[Trade Lifecycle] Position Closed (SELL) -> Trade ID: {current_trade_id} | Exit Price: ₹{live_price}")
        else:
            trade_complete = True

    elif command == "HOLD":
        if not prev_trade_complete:
            trade_complete = False
        else:
            current_trade_id = None
            trade_complete = True
            trade_details = {}

    elif command == "WAIT":
        if not prev_trade_complete:
            current_trade_id = prev_trade_id
            trade_complete = False
        else:
            current_trade_id = None
            trade_complete = True
            trade_details = {}

    # 6. Append enriched structured record to state (including selected_skill for eval tracking)
    structured_record = {
        "stock_name": ticker,
        "timestamp": timestamp,
        "selected_skill": selected_skill,
        "skill_router_why": skill_router_why,
        "trade_id": current_trade_id,
        "trade_complete": trade_complete,
        "trade_details": trade_details,
        "decision": decision_dict,
    }

    intraday_list = list(state.get("intraday_decision", []))
    intraday_list.append(structured_record)

    print(f"[Intraday Decision Node] Decision: {command} | Trade ID: {current_trade_id} | Trade Complete: {trade_complete}")
    print(f"[Intraday Decision Node] Rationale: {decision_dict.get('rationale_code')}")

    return {"intraday_decision": intraday_list}
