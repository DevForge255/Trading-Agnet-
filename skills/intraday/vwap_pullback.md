# INTRADAY SKILL: VWAP & 20 EMA PULLBACK PLAYBOOK

> *Use this skill purely as a contextual reference lens—NOT a rigid rulebook or binary checklist. Rely on your own market judgment.*

## State-Action Boundary & Guardrail
- **System Mode:** Long-Only Intraday (`trade_complete == True` / Flat State).
- **Valid Actions:** **`BUY`** or **`WAIT`** only. (Never output `SELL` or `HOLD` when flat.)
- **Data Integrity Fallback:** If any core metric (`20 EMA`, `VWAP`, `RVOL`, `ATR`, or `Nifty 50`) is missing, zero, or stale, output **`WAIT`** immediately and flag the data gap.

## Regime Context
Typically relevant when the intraday trend feels **constructively bullish**, while price is **pulling back or resting** near intraday VWAP or the rising 20 EMA.

## Reference Perspective
- **Healthy Pullback vs. Distribution:** A calm dip toward VWAP or the 20 EMA on quieter volume—followed by stabilizing price action or buyer rejection wicks—often reflects an institutional reload zone supportive of **`BUY`**.
- **Respecting Active Selling:** If sellers are aggressively pushing through VWAP with heavy red volume and weak closes, default to **`WAIT`** until buyers demonstrate genuine absorption.
- **Disconfirming Check (For Early Entry):** Before calling **`BUY`** during a pullback, explicitly note what confirms buyers have stopped the dip (not just price touching the line).
- **Risk Framing:** Entries closer to VWAP/20 EMA naturally allow tighter invalidation; anchor your stop-loss and target against **ATR** (using ~1.5×–2× ATR risk vs. ~4× ATR reward as a flexible reference anchor, adjusted to structure).