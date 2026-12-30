# INTRADAY SKILL: BEARISH & DEFENSIVE PLAYBOOK

> *Use this skill purely as a contextual reference lens—NOT a rigid rulebook or binary checklist. Rely on your own market judgment.*

## State-Action Boundary & Guardrail
- **System Mode:** Long-Only Intraday (`trade_complete == True` / Flat State).
- **Valid Actions:** **`BUY`** or **`WAIT`** only. (Never output `SELL` or `HOLD` when flat.)
- **Data Integrity Fallback:** If any core metric (`20 EMA`, `VWAP`, `RVOL`, `ATR`, or `Nifty 50`) is missing, zero, or stale, output **`WAIT`** immediately and flag the data gap.

## Regime Context
Typically relevant when **Nifty 50 leans Bearish (below falling 20 EMA)** and/or the stock is trading under a falling 20 EMA and intraday VWAP with overhead supply.

## Reference Perspective
- **Defensive Posture:** Buying into falling structure during a weak index session carries elevated trap risk; defaulting to **`WAIT`** when flat protects capital and is a high-quality active decision.
- **Disconfirming Check (Override Gate for `BUY`):** You may still authorize **`BUY`** if genuine institutional relative strength appears, **only after explicitly answering in your reasoning:**
  1. *What concrete evidence proves buyers are absorbing supply despite the weak index/regime (e.g., firm hold above VWAP with expanding RVOL and strong closing candles)?*
  2. *What specific structural level invalidates this relative-strength thesis?*
- **Risk Framing:** Because counter-regime entries face heavier headwinds, use **ATR** as a strict sanity check—ensure stop-loss breathing room (typically ~1.5×–2× ATR anchor, adjusted to structure) still leaves realistic reward potential before stepping in.