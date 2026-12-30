from typing import Any, Dict, List
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import yfinance as yf


def compute_session_vwap(today_candles: List[Dict[str, Any]], fallback_price: float) -> float:
    """
    Computes cumulative intraday VWAP (resets daily at 9:15 AM IST):
        Typical Price (TP) = (High + Low + Close) / 3
        VWAP = sum(TP * Volume) / sum(Volume)
    """
    if not today_candles:
        return round(float(fallback_price), 2)

    cum_tp_vol = 0.0
    cum_vol = 0.0
    for c in today_candles:
        vol = float(c.get("volume", 0) or 0)
        if vol <= 0:
            continue
        tp = (float(c["high"]) + float(c["low"]) + float(c["close"])) / 3.0
        cum_tp_vol += tp * vol
        cum_vol += vol

    if cum_vol <= 0:
        return round(float(fallback_price), 2)
    return round(cum_tp_vol / cum_vol, 2)


def compute_intraday_atr_14(candles_15m: List[Dict[str, Any]], fallback_price: float) -> float:
    """
    Computes 15-minute ATR(14) in-memory from recent completed 15m candles
    so intraday stop-loss (2x ATR) and target (4x ATR) match the 15m timeframe.
    """
    if not candles_15m or len(candles_15m) < 2:
        return round(max(0.5, float(fallback_price) * 0.004), 2)

    df = pd.DataFrame(candles_15m)
    high_low = df["high"] - df["low"]
    high_prev_close = (df["high"] - df["close"].shift(1)).abs()
    low_prev_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    window = min(14, len(true_range))
    atr_val = float(true_range.rolling(window=window).mean().iloc[-1])
    if pd.isna(atr_val) or atr_val <= 0:
        return round(max(0.5, float(fallback_price) * 0.004), 2)
    return round(atr_val, 2)


def compute_nifty_benchmark(closes: List[float], timeframe: str = "15m") -> Dict[str, Any]:
    """
    Computes Market Benchmark (Nifty 50 ^NSEI) trend using 20 EMA slope & price relationship.
    Does not rely on ^NSEI volume (often 0 on Yahoo Finance).
    """
    if not closes or len(closes) < 2:
        return {
            "index": "^NSEI",
            "timeframe": timeframe,
            "nifty_close": None,
            "nifty_ema_20": None,
            "nifty_status": "Unavailable",
        }

    s = pd.Series(closes, dtype=float)
    ema_20_series = s.ewm(span=20, adjust=False).mean()

    nifty_close = round(float(s.iloc[-1]), 2)
    nifty_ema20 = round(float(ema_20_series.iloc[-1]), 2)
    nifty_prev_ema20 = round(float(ema_20_series.iloc[-2]), 2)

    if nifty_close > nifty_ema20 and nifty_ema20 > nifty_prev_ema20:
        nifty_status = "Bullish (Above rising 20 EMA)"
    elif nifty_close < nifty_ema20 and nifty_ema20 < nifty_prev_ema20:
        nifty_status = "Bearish (Below falling 20 EMA)"
    else:
        nifty_status = "Sideways / Choppy"

    return {
        "index": "^NSEI",
        "timeframe": timeframe,
        "nifty_close": nifty_close,
        "nifty_ema_20": nifty_ema20,
        "nifty_prev_ema_20": nifty_prev_ema20,
        "nifty_status": nifty_status,
    }


def apply_calculations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies quantitative formulas strictly matching the Architecture Specification (In-Memory):
    1. 20 EMA (Trend & Momentum Baseline)
    2. RVOL (Relative Volume = Current Volume / 20-Day SMA Volume)
    3. ATR 14 (Dynamic Volatility)
    """
    data = df.copy()

    # Normalize column names (support both 'Close' and 'close')
    col_map = {str(c).lower(): c for c in data.columns}
    close_c = col_map.get("close", "close")
    vol_c = col_map.get("volume", "volume")
    high_c = col_map.get("high", "high")
    low_c = col_map.get("low", "low")

    # 1. 20 EMA
    data["ema_20"] = data[close_c].ewm(span=20, adjust=False).mean()

    # 2. RVOL (Relative Volume)
    vol_20ma = data[vol_c].rolling(window=20).mean()
    data["rvol"] = data[vol_c] / vol_20ma.replace(0, np.nan)

    # 3. Volatility / ATR (14)
    high_low = data[high_c] - data[low_c]
    high_prev_close = (data[high_c] - data[close_c].shift(1)).abs()
    low_prev_close = (data[low_c] - data[close_c].shift(1)).abs()
    true_range = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    data["atr_14"] = true_range.rolling(window=14).mean()

    # 4. Rolling 20-Day Anchored VWAP (for EOD / swing institutional cost basis)
    typical_price = (data[high_c] + data[low_c] + data[close_c]) / 3.0
    tp_vol_20 = (typical_price * data[vol_c]).rolling(window=20).sum()
    vol_20 = data[vol_c].rolling(window=20).sum()
    data["vwap_20d"] = tp_vol_20 / vol_20.replace(0, np.nan)

    return data


def calculate_indicators_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculation Node (100% In-Memory, Zero CSV Disk Writes):
    1. If trade_active == True (Intraday Mode):
       - Computes 15m 20 EMA and 15m RVOL in-memory from cached 15m closes & volumes.
       - Retrieves or calculates daily ATR(14) boundaries in-memory.
       - Enriches `intraday_stock_data`.
    2. If trade_active == False (EOD / Macro Mode):
       - Computes EMA_20, RVOL, and ATR_14 in-memory from `yearly_stock_data`.
       - Enriches `stock_data` with indicators and checklist.
    """
    trade_active = bool(state.get("trade_active", False))
    ticker_symbol = state.get("ticker", "RELIANCE.NS").strip().upper()

    # =========================================================================
    # BRANCH 1: INTRADAY ACTIVE TRADING MODE (trade_active == True)
    # =========================================================================
    if trade_active:
        print(f"\n[Calculation Node] Intraday Mode (trade_active=True). Calculating 15m parameters for '{ticker_symbol}'...")
        intraday_data = dict(state.get("intraday_stock_data", {}))
        if not intraday_data:
            raise ValueError("AgentState does not have 'intraday_stock_data'! Run retrieval node first.")

        live_price = float(intraday_data.get("live_price", 0.0))

        # Compute true 15-minute ATR(14) in-memory from completed 15m candles (matches 15m timeframe!)
        recent_candles_15m = intraday_data.get("recent_candles_15m", [])
        atr_14_15m = compute_intraday_atr_14(recent_candles_15m, fallback_price=live_price)

        # Calculate 15m 20 EMA in-memory from cached recent_closes_15m (ZERO redundant network call)
        recent_closes = intraday_data.get("recent_closes_15m", [])
        if recent_closes:
            ema_20_15m = round(float(pd.Series(recent_closes, dtype=float).ewm(span=20, adjust=False).mean().iloc[-1]), 2)
        else:
            ema_20_15m = live_price

        # Calculate cumulative session VWAP (resets daily at 9:15 AM IST, completed candles only)
        today_candles_15m = intraday_data.get("today_candles_15m", [])
        session_vwap = compute_session_vwap(today_candles_15m, fallback_price=live_price)
        is_above_vwap = bool(live_price >= session_vwap)

        # Calculate Market Benchmark (Nifty 50 ^NSEI 15m 20 EMA trend)
        nifty_closes_15m = intraday_data.get("nifty_closes_15m", [])
        market_benchmark = compute_nifty_benchmark(nifty_closes_15m, timeframe="15m")

        # Calculate 15m RVOL in-memory from cached recent_volumes_15m (ZERO redundant network call)
        recent_volumes = intraday_data.get("recent_volumes_15m", [])
        if len(recent_volumes) >= 20:
            vol_20ma = sum(recent_volumes[-20:]) / 20.0
            current_vol = recent_volumes[-1]
            rvol_15m = round(float(current_vol / vol_20ma), 2) if vol_20ma > 0 else 1.0
        else:
            rvol_15m = 1.0

        candle_15m = intraday_data.get("candle_15m", {})
        c_open = float(candle_15m.get("open", live_price))
        c_close = float(candle_15m.get("close", live_price))
        is_green = bool(c_close > c_open)

        # Update intraday_stock_data with ready-to-evaluate parameters
        intraday_data.update({
            "stock_name": ticker_symbol,
            "stock": ticker_symbol,
            "ema_20": ema_20_15m,
            "vwap": session_vwap,
            "is_above_vwap": is_above_vwap,
            "market_benchmark": market_benchmark,
            "projected_rvol": rvol_15m,
            "atr_14": atr_14_15m,
            "is_green_candle": is_green,
            "trigger_event": (
                f"Price ₹{live_price} vs 15m 20 EMA ₹{ema_20_15m} | VWAP ₹{session_vwap} "
                f"| Nifty 50: {market_benchmark['nifty_status']} (RVOL: {rvol_15m}x)"
            ),
        })

        print(
            f"[Calculation Node] Intraday metrics: 15m 20 EMA ₹{ema_20_15m} | VWAP ₹{session_vwap} | "
            f"15m RVOL {rvol_15m}x | 15m ATR(14) ₹{atr_14_15m} | Nifty 50: {market_benchmark['nifty_status']}"
        )
        return {"intraday_stock_data": intraday_data}

    # =========================================================================
    # BRANCH 2: EOD / DAILY MACRO MODE (trade_active == False)
    # =========================================================================
    stock_data = dict(state.get("stock_data", {}))
    yearly_candles = stock_data.get("yearly_stock_data", [])
    if not yearly_candles:
        raise ValueError("AgentState does not have 'yearly_stock_data'! Run retrieving_node first.")

    print(f"\n[Calculation Node] Processing {len(yearly_candles)} daily candles in-memory for '{ticker_symbol}'...")
    df = pd.DataFrame(yearly_candles)

    # Apply mathematical calculations in-memory
    print("[Calculation Node] Calculating 20 EMA, RVOL, and ATR(14)...")
    updated_df = apply_calculations(df)

    # Extract latest indicators and parameters
    latest_row = updated_df.iloc[-1]
    latest_open = float(latest_row["open"])
    latest_high = float(latest_row["high"])
    latest_low = float(latest_row["low"])
    latest_close = float(latest_row["close"])
    latest_volume = int(latest_row["volume"])

    ema_20 = float(latest_row["ema_20"]) if pd.notna(latest_row["ema_20"]) else None
    rvol = float(latest_row["rvol"]) if pd.notna(latest_row["rvol"]) else None
    atr_14 = float(latest_row["atr_14"]) if pd.notna(latest_row["atr_14"]) else None
    vwap_20d = float(latest_row["vwap_20d"]) if pd.notna(latest_row["vwap_20d"]) else None

    # Compute Daily Market Benchmark (Nifty 50 ^NSEI 20 EMA trend)
    nifty_daily_closes = stock_data.get("nifty_daily_closes", [])
    market_benchmark = compute_nifty_benchmark(nifty_daily_closes, timeframe="1d")

    year_high = float(updated_df["high"].max())
    year_low = float(updated_df["low"].min())

    # Format enriched yearly_stock_data list
    clean_df = updated_df[["date", "open", "high", "low", "close", "volume", "ema_20", "vwap_20d", "rvol", "atr_14"]].round(2)
    enriched_yearly_stock_data = [
        {k: (None if pd.isna(v) else v) for k, v in r.items()}
        for r in clean_df.to_dict(orient="records")
    ]

    # Update stock_data dictionary with all ready-to-use parameters
    stock_data.update({
        "stock_name": ticker_symbol,
        "yearly_stock_data": enriched_yearly_stock_data,
        "ticker": ticker_symbol,
        "total_candles": len(updated_df),
        "latest_date": str(latest_row.get("date", "")),
        "open": round(latest_open, 2),
        "high": round(latest_high, 2),
        "low": round(latest_low, 2),
        "close": round(latest_close, 2),
        "volume": latest_volume,
        "year_high": round(year_high, 2),
        "year_low": round(year_low, 2),
        "indicators": {
            "ema_20": round(ema_20, 2) if ema_20 else None,
            "vwap_20d": round(vwap_20d, 2) if vwap_20d else None,
            "rvol": round(rvol, 2) if rvol else None,
            "atr_14": round(atr_14, 2) if atr_14 else None,
        },
        "market_benchmark": market_benchmark,
        "checklist": {
            "is_above_20_ema": bool(latest_close > ema_20) if ema_20 else False,
            "is_above_vwap_20d": bool(latest_close >= vwap_20d) if vwap_20d else False,
            "is_green_day": bool(latest_close > latest_open),
            "is_high_rvol": bool(rvol >= 1.5) if rvol else False,
            "suggested_stop_loss": round(latest_close - (2 * atr_14), 2) if atr_14 else None,
        }
    })

    print(
        f"[Calculation Node] Indicators calculated: 20 EMA ₹{stock_data['indicators']['ema_20']} | "
        f"20D VWAP ₹{stock_data['indicators']['vwap_20d']} | RVOL {stock_data['indicators']['rvol']} | "
        f"ATR(14) ₹{stock_data['indicators']['atr_14']} | Nifty 50: {market_benchmark['nifty_status']}"
    )
    return {"stock_data": stock_data}
