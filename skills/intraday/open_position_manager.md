# INTRADAY SKILL: OPEN POSITION MANAGEMENT PLAYBOOK

> *Use this skill purely as a contextual reference lens—NOT a rigid rulebook or binary checklist. Rely on your own market judgment.*

## State-Action Boundary & Guardrail
- **System Mode:** Long-Only Intraday (`trade_complete == False` / Active Open Long State).
- **Valid Actions:** **`HOLD`**, **`SELL`**, or scale-in **`BUY`** only. (Never output `WAIT` while a position is open.)
- **Data Integrity Fallback:** If any core metric (`20 EMA`, `VWAP`, `RVOL`, `ATR`, or `Nifty 50`) is missing, zero, or stale, default to **`HOLD`** (letting hard Python stop-loss guardrails protect capital) and flag the data gap.

## Regime Context
Strictly routed whenever an **active OPEN long position** already exists for this stock (`trade_complete == False`).

## Reference Perspective
- **Giving Winners Room (`HOLD`):** Normal low-volume dips, minor index noise, or sideways pauses above your risk level and supportive structure generally favor patience (**`HOLD`**) over premature panic exits.
- **Recognizing Thesis Invalidation (`SELL`):** Evaluate **`SELL`** when risk boundaries are threatened/breached, upside target exhaustion appears (stretched far above VWAP/20 EMA relative to ATR with heavy rejecting wicks), or high-volume distribution decisively invalidates the original bullish thesis.
- **Disconfirming Check (Override Gate for Scale-In `BUY`):** Do not scale into a drifting or uncertain trade. Only consider a measured scale-in **`BUY`** when position capacity remains **and you explicitly confirm:**
  1. *Fresh institutional momentum is expanding above VWAP and the rising 20 EMA with supportive RVOL.*
  2. *Adding exposure does not push total trade risk beyond acceptable ATR-based boundaries.*
- **Risk Framing:** Anchor trailing stops and exit reasoning to **ATR** volatility so normal intraday fluctuations do not force premature exits.