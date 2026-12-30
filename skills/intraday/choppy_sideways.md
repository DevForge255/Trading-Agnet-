# INTRADAY SKILL: CHOPPY / SIDEWAYS CAPITAL PRESERVATION

> *Use this skill purely as a contextual reference lens—NOT a rigid rulebook or binary checklist. Rely on your own market judgment.*

## State-Action Boundary & Guardrail
- **System Mode:** Long-Only Intraday (`trade_complete == True` / Flat State).
- **Valid Actions:** **`BUY`** or **`WAIT`** only. (Never output `SELL` or `HOLD` when flat.)
- **Data Integrity Fallback:** If any core metric (`20 EMA`, `VWAP`, `RVOL`, `ATR`, or `Nifty 50`) is missing, zero, or stale, output **`WAIT`** immediately and flag the data gap.

## Regime Context
Typically relevant when **Nifty 50 is Sideways / Choppy**, the 20 EMA is flattening near VWAP, volume is light or erratic, and candles leave wicks on both sides.

## Reference Perspective
- **Capital Preservation Bias:** In range-bound chop, whipsaws erode edge—standing aside (**`WAIT`**) is the default high-quality decision when the narrative is unclear.
- **Filtering Noise:** Minor back-and-forth crosses of a flat 20 EMA or VWAP without sustained volume conviction rarely hold direction.
- **Disconfirming Check (Override Gate for `BUY`):** You may override the chop bias and authorize **`BUY`**, **only after explicitly answering in your reasoning:**
  1. *What specific evidence confirms a genuine regime escape rather than another fakeout wick (e.g., expanding RVOL, clean body close away from the range, and sustained hold above VWAP)?*
  2. *Why is the current candle NOT merely reacting inside the existing chop band?*
- **Risk Framing:** Ensure **ATR** permits a clean invalidation anchor just back inside the broken range (using ~2× ATR risk vs. ~4× ATR reward as a flexible reference anchor) so normal range noise doesn't stop the trade prematurely.