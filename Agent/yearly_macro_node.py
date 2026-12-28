import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from dotenv import load_dotenv
import pandas as pd
from pydantic import BaseModel, Field

from llm_utils import get_openai_client, load_skill_prompt

load_dotenv()


# =====================================================================
# 1. Pydantic Output Schemas (Tier 1: 1-Year Macro Structural Analysis)
# =====================================================================

class MacroStructuralLevels(BaseModel):
    secular_ceiling_52w_high: float = Field(description="52-Week High")
    secular_floor_52w_low: float = Field(description="52-Week Low")
    major_institutional_poc: float = Field(description="Point of Control / High Volume Price zone")
    trend_regime: Literal["LONG_TERM_BULLISH", "LONG_TERM_BEARISH", "BROAD_CONSOLIDATION"] = Field(
        description="Macro regime classification"
    )


class YearMacroAnalysisOutput(BaseModel):
    ticker: str = Field(description="Stock symbol, e.g. RELIANCE.NS")
    macro_review_date: str = Field(description="Date in YYYY-MM-DD")
    secular_stage: Literal[
        "STAGE_1_ACCUMULATION", "STAGE_2_ADVANCING", "STAGE_3_DISTRIBUTION", "STAGE_4_DECLINING"
    ] = Field(description="Wyckoff / Weinstein Market Cycle Stage")
    range_location_pct: float = Field(
        description="Current location in 52-week range ((Close - 52L)/(52H - 52L))*100"
    )
    macro_structural_levels: MacroStructuralLevels
    macro_risk_assessment: str = Field(
        description="Crisp 2-sentence summary of secular tailwinds, headwind barriers, and institutional levels"
    )


# =====================================================================
# 2. LLM Handler for 1-Year Macro Structural Analysis
# =====================================================================

def analyze_year_macro_with_llm(stock_data: Dict[str, Any]) -> YearMacroAnalysisOutput:
    """
    Executes Skill 1 (1-Year Macro Structural Analysis) via LLM.
    Uses full 1-year sequence from stock_data['yearly_stock_data'].
    """
    system_prompt = load_skill_prompt("skill_1_yearly_macro_structural_analysis.md")
    client = get_openai_client()

    ticker = stock_data.get("ticker", "UNKNOWN")
    latest_date = stock_data.get("latest_date", "")
    total_candles = stock_data.get("total_candles", 248)
    close_price = stock_data.get("close", 0.0)
    year_high = stock_data.get("year_high", close_price)
    year_low = stock_data.get("year_low", close_price)

    indicators = stock_data.get("indicators", {})
    ema_200 = indicators.get("ema_200", close_price)
    rvol = indicators.get("rvol", 1.0)

    # Range location %
    if year_high > year_low:
        range_location_pct = round(((close_price - year_low) / (year_high - year_low)) * 100, 2)
    else:
        range_location_pct = 50.0

    # Use full 1-year historical candles list directly from stock_data
    full_history_list = stock_data.get("yearly_stock_data", [])

    user_payload = f"""
STOCK TICKER: {ticker}
ANALYSIS DATE: {latest_date}
TOTAL TRADING SESSIONS: {total_candles}

QUANTITATIVE SUMMARY METRICS:
- Current Close: {close_price}
- 52-Week High: {year_high}
- 52-Week Low: {year_low}
- Range Location %: {range_location_pct}%
- 200 EMA Current: {ema_200} (Price is {'ABOVE' if close_price > ema_200 else 'BELOW'} 200 EMA)
- Relative Volume (RVOL): {rvol}

FULL 1-YEAR HISTORICAL DATASET LIST ({len(full_history_list)} SESSIONS FOR CYCLE & STAGE IDENTIFICATION):
{json.dumps(full_history_list, indent=1)}
"""

    tier1_model = os.getenv("TIER1_MACRO_MODEL", "gpt-6.1-sol").strip()
    response = client.beta.chat.completions.parse(
        model=tier1_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
        response_format=YearMacroAnalysisOutput,
    )
    return response.choices[0].message.parsed


# =====================================================================
# 3. LangGraph Node for Yearly Macro Structural Analysis
# =====================================================================

def yearly_macro_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tier 1 Node: Executes 1-Year Structural Analysis.
    Only triggered if no analysis exists or >= 365 days have elapsed.
    """
    stock_data = state.get("stock_data", {})
    ticker = stock_data.get("ticker", state.get("ticker", "RELIANCE.NS"))

    print(f"\n[Yearly Macro Node] Executing 1-Year Structural Analysis for {ticker} (GPT-6.1 Sol)...")
    year_analysis_obj = analyze_year_macro_with_llm(stock_data)
    year_analysis_dict = year_analysis_obj.model_dump()

    year_list = list(state.get("year_analysis", []))
    year_list.append({
        "stock_name": ticker,
        "analysis": year_analysis_dict,
    })

    print(f"[Yearly Macro Node] Completed: Secular Stage: {year_analysis_obj.secular_stage} | Range: {year_analysis_obj.range_location_pct}%")
    return {"year_analysis": year_list}
