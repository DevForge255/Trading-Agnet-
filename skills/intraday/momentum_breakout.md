# INTRADAY SKILL: MOMENTUM BREAKOUT PLAYBOOK

> *Use this skill purely as a contextual reference lens—NOT a rigid rulebook or binary checklist. Rely on your own market judgment.*

## State-Action Boundary & Guardrail
- **System Mode:** Long-Only Intraday (`trade_complete == True` / Flat State).
- **Valid Actions:** **`BUY`** or **`WAIT`** only. (Never output `SELL` or `HOLD` when flat.)
- **Data Integrity Fallback:** If any core metric (`20 EMA`, `VWAP`, `RVOL`, `ATR`, or `Nifty 50`) is missing, zero, or stale, output **`WAIT`** immediately and flag the data gap.

## Regime Context
Typically relevant when the broader index and stock lean toward **bullish expansion** (Nifty 50 supportive, price holding above a rising 20 EMA and intraday VWAP, with healthy RVOL participation).

## Reference Perspective
- **Reading Institutional Fuel:** When buyers reclaim or accelerate above VWAP and the 20 EMA with meaningful volume and strong closing candles, the narrative leans constructive for **`BUY`** participation rather than waiting for textbook perfection.
- **Exhaustion & Anti-Chase Check:** Weigh how stretched price already is relative to **ATR**—if price has sprinted far beyond VWAP/20 EMA with rejecting upper wicks or climax volume, explicitly evaluate whether waiting (**`WAIT`**) offers better risk balance than chasing an extreme.
- **Risk Framing:** Use **ATR** as a practical guide for stop-loss breathing room and reward potential (e.g., around 2× ATR risk vs. 4× ATR reward as a reference anchor, adjusted to chart structure).
- **Open-Position Note:** This skill strictly evaluates *new entries from a flat state*. Do not issue scale-in instructions here.