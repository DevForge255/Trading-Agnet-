import json
import os
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from llm_utils import get_openai_client

load_dotenv()

# Default base skill used whenever the router times out, errors, or returns an unknown skill
BASE_INTRADAY_SKILL = "skill_3_execution_decision_engine.md"

# Catalog of available intraday skills (preloaded in Redis by init_skill_cache)
INTRADAY_SKILL_CATALOG: Dict[str, str] = {
    "intraday/momentum_breakout.md": (
        "Bullish expansion, breakout, or strong relative strength: stock is trading ABOVE BOTH its 20 EMA "
        "and intraday VWAP with strong green candle structure and supportive/expanding RVOL "
        "(choose this even if Nifty 50 is weak/bearish when the stock itself shows clear relative strength)."
    ),
    "intraday/vwap_pullback.md": (
        "Healthy uptrend pullback regime: constructive trend with stock holding above or testing near "
        "its 20 EMA / VWAP on quieter volume before resuming upward."
    ),
    "intraday/choppy_sideways.md": (
        "Sideways / choppy whipsaw regime: flat 20 EMA tangled right around VWAP, low/erratic RVOL, "
        "mixed wicks without clear direction — capital preservation focus."
    ),
    "intraday/bearish_defensive.md": (
        "Bearish / weak stock regime: the STOCK ITSELF is trading BELOW its 20 EMA and/or BELOW intraday VWAP "
        "with overhead supply or weak/red price action (especially when Nifty 50 is also bearish)."
    ),
    "intraday/open_position_manager.md": (
        "Active open position management: use when an OPEN long trade already exists (has_open_position=True) "
        "to decide between HOLD, trailing stop / SELL exit, or high-conviction scale-in BUY."
    ),
    BASE_INTRADAY_SKILL: (
        "General balanced intraday execution philosophy (base fallback skill covering all 5 indicators holistically)."
    ),
}


class SkillRouterOutput(BaseModel):
    selected_skill: str = Field(
        description="Exact skill key chosen from the provided skill catalog (e.g. 'intraday/bearish_defensive.md')"
    )
    why_cause: str = Field(
        description="Concise single-sentence reason explaining why this skill fits the current market snapshot"
    )


def route_skill_with_llm(
    router_payload: Dict[str, Any],
    timeout_seconds: Optional[float] = None,
) -> SkillRouterOutput:
    """
    Lightweight LLM Skill Router:
    Inspects all live intraday inputs + available skill catalog and returns ONLY
    the single best skill key and its brief why_cause.
    """
    client = get_openai_client()
    timeout_val = timeout_seconds if timeout_seconds is not None else float(
        os.getenv("SKILL_ROUTER_TIMEOUT", "6.0").strip()
    )
    router_model = os.getenv(
        "SKILL_ROUTER_MODEL",
        os.getenv("TIER3_INTRADAY_MODEL", "gpt-6.1-terra"),
    ).strip()

    catalog_lines = "\n".join(
        f"- `{skill_key}`: {desc}" for skill_key, desc in INTRADAY_SKILL_CATALOG.items()
    )

    system_prompt = f"""You are a fast Intraday Trading Skill Router.
Your ONLY job is to pick the SINGLE best skill key from the catalog below based on the live market snapshot and position status.
Do NOT make a BUY/SELL/WAIT decision—only select the most appropriate skill and explain why in one concise sentence.

AVAILABLE SKILLS (return the exact key string):
{catalog_lines}
"""

    user_prompt = f"""LIVE INTRADAY SNAPSHOT:
{json.dumps(router_payload, indent=2)}

Pick the single best skill key from the catalog and state the concise why_cause."""

    response = client.beta.chat.completions.parse(
        model=router_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=SkillRouterOutput,
        timeout=timeout_val,
    )
    return response.choices[0].message.parsed


def skill_router_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph Node (sits between calculate_indicators and intraday_decision):
    1. Sends all intraday inputs + skill catalog to the LLM router.
    2. Stores `selected_skill` and `skill_router_why` in AgentState.
    3. On timeout, API failure, or invalid skill key -> falls back cleanly to BASE_INTRADAY_SKILL.
    """
    ticker = state.get("ticker", "RELIANCE.NS")
    intraday_data = state.get("intraday_stock_data", {})
    if not intraday_data:
        raise ValueError("AgentState does not have 'intraday_stock_data'! Run calculation_node first.")

    # Inspect open position status for routing context
    previous_decisions = [r for r in state.get("intraday_decision", []) if r.get("stock_name") == ticker]
    last_record = previous_decisions[-1] if previous_decisions else {}
    has_open_position = not last_record.get("trade_complete", True) and bool(last_record.get("trade_id"))

    # Extract latest EOD posture ONLY if recent (within last 4 days) to avoid stale plans
    eod_list = state.get("eod_analysis", [])
    eod_posture = "None"
    if eod_list:
        matching_eod = [r for r in eod_list if r.get("stock_name") == ticker]
        if matching_eod:
            latest_eod = matching_eod[-1].get("analysis", {})
            eod_ts_str = str(latest_eod.get("eod_timestamp", ""))[:10]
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
                plan = latest_eod.get("tomorrow_plan", {})
                eod_posture = f"{plan.get('posture')} (Trigger: {plan.get('trigger_threshold')})"

    router_payload = {
        "ticker": ticker,
        "timestamp": intraday_data.get("timestamp"),
        "live_price": intraday_data.get("live_price"),
        "today_open": intraday_data.get("today_open"),
        "candle_15m": intraday_data.get("candle_15m", {}),
        "ema_20": intraday_data.get("ema_20"),
        "vwap": intraday_data.get("vwap"),
        "is_above_vwap": intraday_data.get("is_above_vwap"),
        "projected_rvol": intraday_data.get("projected_rvol"),
        "atr_14": intraday_data.get("atr_14"),
        "is_green_candle": intraday_data.get("is_green_candle"),
        "market_benchmark": intraday_data.get("market_benchmark", {}),
        "yesterday_eod_posture": eod_posture,
        "has_open_position": has_open_position,
    }

    print(f"\n[Skill Router Node] Routing best intraday skill for {ticker}...")
    try:
        router_out = route_skill_with_llm(router_payload)
        chosen = (router_out.selected_skill or "").strip().strip("`")
        why_cause = (router_out.why_cause or "").strip()

        if chosen not in INTRADAY_SKILL_CATALOG:
            print(f"[Skill Router Warning] Unknown skill '{chosen}' returned; falling back to base skill '{BASE_INTRADAY_SKILL}'.")
            return {
                "selected_skill": BASE_INTRADAY_SKILL,
                "skill_router_why": f"Fallback to base skill (router returned unknown key '{chosen}').",
                "skill_router_fallback": True,
            }

        print(f"[Skill Router Node] Selected Skill: '{chosen}' | Why: {why_cause}")
        return {
            "selected_skill": chosen,
            "skill_router_why": why_cause,
            "skill_router_fallback": False,
        }

    except Exception as err:
        print(f"[Skill Router Fallback] Router failed/timed out ({err}). Using base skill '{BASE_INTRADAY_SKILL}'.")
        return {
            "selected_skill": BASE_INTRADAY_SKILL,
            "skill_router_why": f"Fallback to base skill due to router error/timeout: {err}",
            "skill_router_fallback": True,
        }
