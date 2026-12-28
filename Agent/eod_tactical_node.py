import json
import os
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from llm_utils import get_openai_client, load_skill_prompt

load_dotenv()


# =====================================================================
# 1. Pydantic Output Schemas (Tier 2: EOD Tactical Context & Tomorrow Plan)
# =====================================================================

class CandleEvaluation(BaseModel):
    candle_color: Literal["GREEN", "RED", "NEUTRAL_DOJI"]
    candle_type: Literal["EXPANSION", "ABSORPTION_AT_RESISTANCE", "REJECTION", "INDECISION"]
    rvol_status: Literal["INSTITUTIONAL_VOLUME_SURGE", "NORMAL_VOLUME", "DRY_LOW_VOLUME"]
    inflection_proximity: Literal["INSIDE_INFLECTION_ZONE", "CLEAR_TREND_ZONE"]


class TomorrowPlan(BaseModel):
    posture: Literal["PREPARE_BUY", "PREPARE_EXIT", "WATCHLIST_ONLY", "AVOID"]
    trigger_threshold: float = Field(description="Exact numeric trigger price for tomorrow")
    trigger_condition: str = Field(description="Explicit If-Then rule for tomorrow's session")
    invalidation_price: float = Field(description="Level where the setup is officially invalidated")


class EODTacticalAnalysisOutput(BaseModel):
    ticker: str
    eod_timestamp: str
    candle_evaluation: CandleEvaluation
    contextual_narrative: str = Field(
        description="Narrative of what buyers and sellers contested today relative to 20 EMA"
    )
    tomorrow_plan: TomorrowPlan


# =====================================================================
# 2. LLM Handler for EOD Tactical Analysis
# =====================================================================

def analyze_eod_tactical_with_llm(
    stock_data: Dict[str, Any],
    macro_summary: Optional[Dict[str, Any]] = None,
    previous_eod_analysis: Optional[Dict[str, Any]] = None,
    yesterday_candle: Optional[Dict[str, Any]] = None,
) -> EODTacticalAnalysisOutput:
    """
    Executes Skill 2 (End-of-Day Tactical Context Analysis) via LLM.
    """
    system_prompt = load_skill_prompt("skill_2_end_of_day_tactical_context_analysis.md")
    client = get_openai_client()

    ticker = stock_data.get("ticker", "UNKNOWN")
    latest_date = stock_data.get("latest_date", "")

    open_price = stock_data.get("open", 0.0)
    high_price = stock_data.get("high", 0.0)
    low_price = stock_data.get("low", 0.0)
    close_price = stock_data.get("close", 0.0)
    volume = stock_data.get("volume", 0)

    indicators = stock_data.get("indicators", {})
    ema_20 = indicators.get("ema_20", close_price)
    vwap_20d = indicators.get("vwap_20d")
    rvol = indicators.get("rvol", 1.0)
    atr_14 = indicators.get("atr_14", 0.0)
    market_benchmark = stock_data.get("market_benchmark", {})
    nifty_status = market_benchmark.get("nifty_status", "Unavailable")
    nifty_close = market_benchmark.get("nifty_close")
    nifty_ema20 = market_benchmark.get("nifty_ema_20")
    checklist = stock_data.get("checklist", {})

    macro_context_str = json.dumps(macro_summary, indent=2) if macro_summary else "Optional Tier 1 Macro Analysis not provided — evaluate solely using today's OHLCV, 20 EMA, 20D VWAP, Nifty 50 Benchmark, RVOL, and ATR(14). Do NOT block tomorrow's plan due to missing Tier 1 or 50 EMA."
    previous_plan_str = json.dumps(previous_eod_analysis.get("tomorrow_plan", {}), indent=2) if previous_eod_analysis else "None (First session execution)."
    yesterday_candle_str = json.dumps(yesterday_candle, indent=2) if yesterday_candle else "None"

    user_payload = f"""
STOCK TICKER: {ticker}
TODAY'S DATE: {latest_date}

TIER 1 MACRO STRUCTURAL CONTEXT (FROM PREVIOUS YEAR ANALYSIS):
{macro_context_str}

PREVIOUS EOD TOMORROW PLAN (ESTABLISHED YESTERDAY):
{previous_plan_str}

PREVIOUS DAY'S CANDLE BENCHMARK (YESTERDAY SESSION):
{yesterday_candle_str}

TODAY'S EOD CANDLE PARAMETERS (CURRENT SESSION TO EVALUATE):
- Open: {open_price}
- High: {high_price}
- Low: {low_price}
- Close: {close_price}
- Candle Color: {'GREEN' if close_price > open_price else 'RED'}
- Volume: {volume}
- 20 EMA: {ema_20} (Price is {'ABOVE' if close_price > ema_20 else 'BELOW'} 20 EMA)
- 20-Day Anchored VWAP: {vwap_20d} ({'ABOVE' if vwap_20d and close_price >= vwap_20d else 'BELOW/NA'} 20D VWAP)
- Market Benchmark (Nifty 50 ^NSEI): {nifty_status} (Close: {nifty_close} vs 20 EMA: {nifty_ema20})
- Relative Volume (RVOL): {rvol} ({'HIGH INSTITUTIONAL VOLUME >= 1.5' if rvol >= 1.5 else 'NORMAL/LOW VOLUME'})
- ATR(14) Volatility: {atr_14}
- Checklist Evaluation: Above 20 EMA = {checklist.get('is_above_20_ema')}, Above 20D VWAP = {checklist.get('is_above_vwap_20d')}, Green Day = {checklist.get('is_green_day')}, High RVOL = {checklist.get('is_high_rvol')}
"""

    tier2_model = os.getenv("TIER2_EOD_MODEL", "gpt-6.1-terra").strip()
    response = client.beta.chat.completions.parse(
        model=tier2_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        response_format=EODTacticalAnalysisOutput,
    )
    return response.choices[0].message.parsed


# =====================================================================
# 3. LangGraph Node for EOD Tactical Analysis
# =====================================================================

def eod_decision_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tier 2 Node: Executes Daily EOD Tactical Analysis when market is closed (trade_active == False).
    Uses existing or freshly calculated Macro analysis from state.
    """
    stock_data = state.get("stock_data", {})
    ticker = stock_data.get("ticker", state.get("ticker", "RELIANCE.NS"))

    # Extract existing macro analysis for this stock
    year_list = state.get("year_analysis", [])
    matching_macro = [r for r in year_list if r.get("stock_name") == ticker]
    macro_summary = matching_macro[-1].get("analysis", {}) if matching_macro else {}

    # Extract yesterday's candle and previous EOD analysis
    previous_eod_record = state.get("eod_analysis", [])[-1] if state.get("eod_analysis") else None
    previous_eod = previous_eod_record.get("analysis", previous_eod_record) if previous_eod_record else None

    yearly_list = stock_data.get("yearly_stock_data", [])
    yesterday_candle = None
    if len(yearly_list) >= 2:
        y_record = yearly_list[-2]
        yesterday_candle = {
            "date": y_record.get("date"),
            "open": y_record.get("open"),
            "high": y_record.get("high"),
            "low": y_record.get("low"),
            "close": y_record.get("close"),
            "volume": y_record.get("volume"),
            "rvol": y_record.get("rvol", 1.0) or 1.0,
            "ema_20": y_record.get("ema_20"),
            "candle_color": "GREEN" if (y_record.get("close") or 0) > (y_record.get("open") or 0) else "RED",
        }

    print(f"\n[EOD Decision Node] Executing EOD Tactical Analysis for {ticker} (GPT-6.1 Terra)...")
    eod_analysis_obj = analyze_eod_tactical_with_llm(
        stock_data=stock_data,
        macro_summary=macro_summary,
        previous_eod_analysis=previous_eod,
        yesterday_candle=yesterday_candle,
    )
    eod_analysis_dict = eod_analysis_obj.model_dump()

    eod_list = list(state.get("eod_analysis", []))
    eod_list.append({
        "stock_name": ticker,
        "analysis": eod_analysis_dict,
    })

    print(f"[EOD Decision Node] Completed: Posture: {eod_analysis_obj.tomorrow_plan.posture} | Trigger: {eod_analysis_obj.tomorrow_plan.trigger_threshold}")
    print(f"[EOD Decision Node] Condition: {eod_analysis_obj.tomorrow_plan.trigger_condition}")

    return {"eod_analysis": eod_list}
