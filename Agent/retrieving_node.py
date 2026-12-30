from datetime import datetime, timedelta, timezone
import warnings
from typing import Any, Dict

# Suppress minor yfinance internal library deprecation warnings
warnings.filterwarnings("ignore")

import pandas as pd
import yfinance as yf


def retrieve_stock_data_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Data Retrieval Node (In-Memory, Zero CSV Disk Writes):
    1. If trade_active == True (Intraday Mode):
       - Fetches latest 15-minute candle snapshot and day's open in-memory.
       - Returns `intraday_stock_data`.
    2. If trade_active == False (EOD / Macro Mode):
       - Fetches full 1-year daily history in-memory directly via yfinance.
       - Returns structured `stock_data` with `yearly_stock_data` list.
    """
    ticker_symbol = state.get("ticker", "").strip().upper()
    if not ticker_symbol:
        raise ValueError("Ticker symbol must be provided in AgentState!")

    trade_active = bool(state.get("trade_active", False))
    ticker = yf.Ticker(ticker_symbol)

    # =========================================================================
    # BRANCH 1: INTRADAY ACTIVE TRADING MODE (trade_active == True)
    # =========================================================================
    if trade_active:
        print(f"\n[Retrieval Node] Active Trading Zone (trade_active=True). Fetching 15m candle for '{ticker_symbol}'...")
        df_15m = ticker.history(period="5d", interval="15m")
        if df_15m.empty:
            raise RuntimeError(f"No 15-minute price data returned for ticker: {ticker_symbol}.")

        # Smart timestamp + volume check: drop iloc[-1] ONLY if it is still forming
        # (open_time + 15m > now_ist) or has Volume == 0; otherwise keep iloc[-1] as completed.
        tz_ist = timezone(timedelta(hours=5, minutes=30))
        now_ist = pd.Timestamp.now(tz=tz_ist)
        last_ts = pd.to_datetime(df_15m.index[-1])
        last_ts_ist = last_ts.tz_localize(tz_ist) if last_ts.tzinfo is None else last_ts.tz_convert(tz_ist)
        last_vol = int(df_15m.iloc[-1]["Volume"])

        is_incomplete = (now_ist < (last_ts_ist + pd.Timedelta(minutes=15))) or (last_vol == 0)
        if is_incomplete and len(df_15m) >= 2:
            print(f"[Retrieval Node] Skipping incomplete live candle ({last_ts_ist.strftime('%H:%M:%S')} IST, Vol={last_vol}); using last completed 15m candle.")
            completed_df_15m = df_15m.iloc[:-1]
        else:
            completed_df_15m = df_15m

        latest_row = completed_df_15m.iloc[-1]
        latest_dt = completed_df_15m.index[-1]
        latest_timestamp = str(pd.to_datetime(latest_dt).strftime("%Y-%m-%d %H:%M:%S"))

        # Compute today's session opening price
        today_date = pd.to_datetime(latest_dt).date()
        today_candles = completed_df_15m[completed_df_15m.index.date == today_date]
        day_open = float(today_candles.iloc[0]["Open"]) if not today_candles.empty else float(latest_row["Open"])

        # Extract recent completed 15m volume, close & OHLC sequences for calculation node (ZERO extra network call)
        recent_volumes = [int(v) for v in completed_df_15m["Volume"].tail(30).tolist()]
        recent_closes = [round(float(c), 2) for c in completed_df_15m["Close"].tail(100).tolist()]
        recent_candles_15m = [
            {
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
            }
            for _, row in completed_df_15m.tail(30).iterrows()
        ]

        # Extract ONLY today's completed 15m candles (since 9:15 AM IST) for cumulative intraday VWAP
        today_candles_15m = [
            {
                "high": round(float(row["High"]), 2),
                "low": round(float(row["Low"]), 2),
                "close": round(float(row["Close"]), 2),
                "volume": int(row["Volume"]),
            }
            for _, row in today_candles.iterrows()
        ]

        # Fetch Nifty 50 (^NSEI) 15m completed closes for Market Benchmark (timestamp check only; ^NSEI volume is often 0)
        nifty_closes_15m = []
        try:
            nifty_df = yf.Ticker("^NSEI").history(period="5d", interval="15m")
            if not nifty_df.empty:
                n_last_ts = pd.to_datetime(nifty_df.index[-1])
                n_last_ts_ist = n_last_ts.tz_localize(tz_ist) if n_last_ts.tzinfo is None else n_last_ts.tz_convert(tz_ist)
                if (now_ist < (n_last_ts_ist + pd.Timedelta(minutes=15))) and len(nifty_df) >= 2:
                    nifty_df = nifty_df.iloc[:-1]
                nifty_closes_15m = [round(float(c), 2) for c in nifty_df["Close"].tail(100).tolist()]
        except Exception as nifty_err:
            print(f"[Retrieval Node Warning] Could not fetch Nifty 50 (^NSEI) 15m data: {nifty_err}")

        intraday_data = {
            "stock_name": ticker_symbol,
            "stock": ticker_symbol,
            "timestamp": latest_timestamp,
            "live_price": round(float(latest_row["Close"]), 2),
            "today_open": round(float(day_open), 2),
            "candle_15m": {
                "open": round(float(latest_row["Open"]), 2),
                "high": round(float(latest_row["High"]), 2),
                "low": round(float(latest_row["Low"]), 2),
                "close": round(float(latest_row["Close"]), 2),
                "volume": int(latest_row["Volume"]),
            },
            "today_candles_15m": today_candles_15m,
            "recent_candles_15m": recent_candles_15m,
            "recent_volumes_15m": recent_volumes,
            "recent_closes_15m": recent_closes,
            "nifty_closes_15m": nifty_closes_15m,
            "current_candle_timeframe": "15m",
            "is_green_candle": bool(float(latest_row["Close"]) > float(latest_row["Open"])),
        }
        print(f"[Retrieval Node] Live 15m candle retrieved: Timestamp {latest_timestamp} | Close ₹{intraday_data['live_price']}")
        return {"intraday_stock_data": intraday_data}

    # =========================================================================
    # BRANCH 2: EOD / DAILY MACRO MODE (trade_active == False)
    # =========================================================================
    print(f"\n[Retrieval Node] EOD/Macro Mode (trade_active=False). Fetching daily history for '{ticker_symbol}'...")
    df = ticker.history(period="1y", interval="1d")

    if df.empty:
        raise RuntimeError(f"No price history retrieved for ticker: {ticker_symbol}. Check ticker name.")

    df = df.sort_index()

    # Extract latest candle details
    latest_row = df.iloc[-1]
    latest_date_str = str(pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d"))

    # Convert dataframe directly into structured yearly_stock_data list in-memory
    export_df = df.copy()
    export_df["date"] = [str(pd.to_datetime(d).strftime("%Y-%m-%d")) for d in export_df.index]
    cols_to_keep = ["date", "Open", "High", "Low", "Close", "Volume"]
    clean_df = export_df[[c for c in cols_to_keep if c in export_df.columns]].rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    }).round(2)

    yearly_stock_data = [
        {k: (None if pd.isna(v) else v) for k, v in r.items()}
        for r in clean_df.to_dict(orient="records")
    ]

    # Fetch Nifty 50 (^NSEI) daily closes for EOD Market Benchmark
    nifty_daily_closes = []
    try:
        nifty_daily_df = yf.Ticker("^NSEI").history(period="6mo", interval="1d")
        if not nifty_daily_df.empty:
            nifty_daily_df = nifty_daily_df.sort_index()
            nifty_daily_closes = [round(float(c), 2) for c in nifty_daily_df["Close"].tail(60).tolist()]
    except Exception as nifty_err:
        print(f"[Retrieval Node Warning] Could not fetch Nifty 50 (^NSEI) daily data: {nifty_err}")

    retrieved_data = {
        "stock_name": ticker_symbol,
        "yearly_stock_data": yearly_stock_data,
        "nifty_daily_closes": nifty_daily_closes,
        "ticker": ticker_symbol,
        "total_candles": len(df),
        "latest_date": latest_date_str,
        "open": round(float(latest_row["Open"]), 2),
        "high": round(float(latest_row["High"]), 2),
        "low": round(float(latest_row["Low"]), 2),
        "close": round(float(latest_row["Close"]), 2),
        "volume": int(latest_row["Volume"]),
    }

    print(f"[Retrieval Node] 1-Year daily history loaded in-memory ({len(df)} candles up to {latest_date_str}).")
    return {"stock_data": retrieved_data}
