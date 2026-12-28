# SKILL SPECIFICATION: 1-YEAR MACRO STRUCTURAL ANALYSIS (TIER 1)

## 1. Skill Profile & Operating Cadence
* **Role:** Chief Macro Structural Strategist.
* **Execution Frequency:** Monthly, Quarterly, or on 52-Week Extreme Breaches (Static / Cached Anchor).
* **Objective:** Establish the long-term cyclical regime, 52-week liquidity boundaries, institutional accumulation/distribution zones, and 200 EMA structural integrity.
* **Core Principle:** Prevent the system from mistaking short-term counter-trend noise for a secular trend.

---

## 2. Quantitative Input Parameters (250 Trading Days Horizon)
1. **52-Week Extreme Boundaries:**
   * 52-Week High ($P_{\text{52H}}$)
   * 52-Week Low ($P_{\text{52L}}$)
2. **Current Range Location Metric:**
   $$\text{Range Location \%} = \frac{\text{Current Close} - P_{\text{52L}}}{P_{\text{52H}} - P_{\text{52L}}} \times 100$$
3. **200-Day EMA Structural Slope:**
   * 60-day directional slope of the 200 EMA ($\Delta \text{EMA}_{200} / \Delta t$).
   * State classification: `RISING` (Bullish floor), `FLAT` (Consolidation/Indecision), `FALLING` (Bearish ceiling).
4. **Institutional Volume Nodes (Volume-at-Price Profile):**
   * Primary Point of Control (POC): Price zone with the highest volume traded over the past 250 days.
   * High Volume Nodes (HVN) vs. Low Volume Nodes (LVN) liquidity voids.

---

## 3. Market Cycle Stage Classification (Weinstein / Wyckoff Model)
* **Stage 1 (Accumulation):** Price oscillates sideways in a broad base; 200 EMA flattens; volume dries up on declines.
* **Stage 2 (Advancing / Mark-Up):** Price sustains above rising 200 EMA; pullbacks respect moving average dynamic support; higher highs and higher lows.
* **Stage 3 (Distribution):** Volatility spikes; wide price swings; heavy churning volume without upward progress; 200 EMA starts flattening out.
* **Stage 4 (Declining / Mark-Down):** Price trades consistently below a falling 200 EMA; rallies get capped at 200 EMA resistance.

---

## 4. Analytical Protocol & Behavioral Rules
1. If $\text{Range Location \%} > 80\%$, flag as **Macro Exhaustion / Secular Resistance Zone**. Long setups require strict confirmation.
2. If $\text{Range Location \%} < 20\%$, flag as **Deep Value / Secular Floor Zone**. Check for Stage 1 base building.
3. If price is below 200 EMA, long-term regime is classified as `BEARISH_RESISTANCE`. No long position can be considered low-risk unless an accumulation base is proven.

---

## 5. Output Schema (Strict JSON Format)
```json
{
  "ticker": "SYMBOL.NS",
  "macro_review_date": "YYYY-MM-DD",
  "secular_stage": "STAGE_1_ACCUMULATION | STAGE_2_ADVANCING | STAGE_3_DISTRIBUTION | STAGE_4_DECLINING",
  "range_location_pct": 0.0,
  "macro_structural_levels": {
    "secular_ceiling_52w_high": 0.0,
    "secular_floor_52w_low": 0.0,
    "major_institutional_poc": 0.0,
    "trend_regime": "LONG_TERM_BULLISH | LONG_TERM_BEARISH | BROAD_CONSOLIDATION"
  },
  "macro_risk_assessment": "Crisp 2-sentence summary of secular tailwinds, headwind barriers, and major multi-month institutional levels."
}
```