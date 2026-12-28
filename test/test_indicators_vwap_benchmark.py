import sys
import unittest
from datetime import timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

from calculation_node import (
    calculate_indicators_node,
    compute_nifty_benchmark,
    compute_session_vwap,
)
from retrieving_node import retrieve_stock_data_node


class TestVWAPAndMarketBenchmark(unittest.TestCase):
    def test_session_vwap_exact_formula(self):
        # Candle 1: TP = (102+98+100)/3 = 100.0, Vol = 1000 -> TP*V = 100,000
        # Candle 2: TP = (113+107+110)/3 = 110.0, Vol = 3000 -> TP*V = 330,000
        # VWAP = 430,000 / 4,000 = 107.50
        candles = [
            {"high": 102.0, "low": 98.0, "close": 100.0, "volume": 1000},
            {"high": 113.0, "low": 107.0, "close": 110.0, "volume": 3000},
        ]
        vwap = compute_session_vwap(candles, fallback_price=110.0)
        self.assertEqual(vwap, 107.5)

    def test_nifty_benchmark_bullish_bearish_and_sideways(self):
        # Steadily rising closes -> Bullish (Above rising 20 EMA)
        bullish_closes = [24000.0 + i * 15.0 for i in range(30)]
        res_bull = compute_nifty_benchmark(bullish_closes, timeframe="15m")
        self.assertEqual(res_bull["nifty_status"], "Bullish (Above rising 20 EMA)")
        self.assertGreater(res_bull["nifty_close"], res_bull["nifty_ema_20"])
        self.assertGreater(res_bull["nifty_ema_20"], res_bull["nifty_prev_ema_20"])

        # Steadily falling closes -> Bearish (Below falling 20 EMA)
        bearish_closes = [24500.0 - i * 15.0 for i in range(30)]
        res_bear = compute_nifty_benchmark(bearish_closes, timeframe="15m")
        self.assertEqual(res_bear["nifty_status"], "Bearish (Below falling 20 EMA)")
        self.assertLess(res_bear["nifty_close"], res_bear["nifty_ema_20"])
        self.assertLess(res_bear["nifty_ema_20"], res_bear["nifty_prev_ema_20"])

        # Flat closes -> Sideways / Choppy
        flat_closes = [24200.0] * 30
        res_flat = compute_nifty_benchmark(flat_closes, timeframe="15m")
        self.assertEqual(res_flat["nifty_status"], "Sideways / Choppy")

    @patch("retrieving_node.yf.Ticker")
    def test_incomplete_iloc_minus_1_skipped_so_rvol_never_zero_and_vwap_benchmark_accurate(self, mock_ticker_cls):
        """
        Simulates yfinance returning an incomplete live candle at iloc[-1] (Volume=0, flat OHLC)
        just 5 seconds after candle open, AND Nifty 50 (^NSEI) having Volume=0 across all candles.
        Verifies:
          1. Incomplete stock iloc[-1] is skipped -> RVOL is accurate (> 0), NOT 0.0x.
          2. VWAP is computed strictly on today's completed candles.
          3. 15m 20 EMA is computed (and 200 EMA is absent).
          4. Nifty 50 (^NSEI) benchmark still works even with Volume=0.
        """
        tz_ist = timezone(timedelta(hours=5, minutes=30))
        # Align timestamps relative to current time so the last candle is guaranteed incomplete
        now_ist = pd.Timestamp.now(tz=tz_ist).floor("15min")
        # Build 25 completed 15m candles + 1 incomplete live candle at `now_ist`
        timestamps = [now_ist - pd.Timedelta(minutes=15 * (25 - i)) for i in range(26)]

        stock_rows = []
        for idx, ts in enumerate(timestamps):
            if idx < 25:
                # Completed candles with healthy volume (last completed candle has 2x volume -> RVOL ~ 1.9x)
                vol = 200000 if idx == 24 else 100000
                base = 400.0 + idx * 0.5
                stock_rows.append({
                    "Open": base,
                    "High": base + 2.0,
                    "Low": base - 1.0,
                    "Close": base + 1.0,
                    "Volume": vol,
                })
            else:
                # Incomplete newly-opened live candle at iloc[-1] (Volume=0, flat OHLC)
                stock_rows.append({
                    "Open": 413.0,
                    "High": 413.0,
                    "Low": 413.0,
                    "Close": 413.0,
                    "Volume": 0,
                })
        stock_df = pd.DataFrame(stock_rows, index=pd.DatetimeIndex(timestamps))

        # Nifty 50 (^NSEI) DataFrame: Volume is ALWAYS 0 on Yahoo Finance!
        nifty_rows = []
        for idx, ts in enumerate(timestamps):
            price = 24000.0 + idx * 10.0
            nifty_rows.append({
                "Open": price,
                "High": price + 5.0,
                "Low": price - 5.0,
                "Close": price,
                "Volume": 0,  # Realistic ^NSEI zero volume
            })
        nifty_df = pd.DataFrame(nifty_rows, index=pd.DatetimeIndex(timestamps))

        def ticker_factory(symbol):
            m = MagicMock()
            if symbol == "^NSEI":
                m.history.return_value = nifty_df
            else:
                m.history.return_value = stock_df
            return m

        mock_ticker_cls.side_effect = ticker_factory

        # 1. Run Retrieval Node (Intraday Mode)
        ret_out = retrieve_stock_data_node({"ticker": "ETERNAL.NS", "trade_active": True})
        intra = ret_out["intraday_stock_data"]

        # Must have skipped the incomplete iloc[-1] candle and picked iloc[-2]
        expected_completed_ts = timestamps[-2].strftime("%Y-%m-%d %H:%M:%S")
        self.assertEqual(intra["timestamp"], expected_completed_ts)
        self.assertEqual(intra["candle_15m"]["volume"], 200000)
        self.assertTrue(intra["is_green_candle"])
        self.assertGreater(len(intra["today_candles_15m"]), 0)
        self.assertEqual(len(intra["nifty_closes_15m"]), 25)  # Incomplete ^NSEI candle also skipped

        # 2. Run Calculation Node (Intraday Mode)
        calc_state = {
            "ticker": "ETERNAL.NS",
            "trade_active": True,
            "stock_data": {"indicators": {"atr_14": 10.0}},
            "intraday_stock_data": intra,
        }
        calc_out = calculate_indicators_node(calc_state)["intraday_stock_data"]

        # Verify RVOL is NOT 0.0 (200000 / ((19*100000 + 200000)/20) = 200000 / 105000 = 1.90)
        self.assertEqual(calc_out["projected_rvol"], 1.9)
        self.assertIn("ema_20", calc_out)
        self.assertNotIn("ema_200", calc_out)
        self.assertIn("vwap", calc_out)
        self.assertGreater(calc_out["vwap"], 0)
        self.assertEqual(calc_out["market_benchmark"]["nifty_status"], "Bullish (Above rising 20 EMA)")

    def test_eod_calculation_includes_ema20_vwap20d_and_nifty_benchmark(self):
        yearly_candles = []
        for i in range(30):
            base = 350.0 + i * 1.5
            yearly_candles.append({
                "date": f"2026-11-{(i % 28) + 1:02d}",
                "open": base,
                "high": base + 3.0,
                "low": base - 2.0,
                "close": base + 2.0,
                "volume": 1000000 + i * 10000,
            })

        state = {
            "ticker": "ETERNAL.NS",
            "trade_active": False,
            "stock_data": {
                "ticker": "ETERNAL.NS",
                "yearly_stock_data": yearly_candles,
                "nifty_daily_closes": [23800.0 + i * 25.0 for i in range(30)],
            },
        }
        out = calculate_indicators_node(state)["stock_data"]

        self.assertIn("ema_20", out["indicators"])
        self.assertNotIn("ema_200", out["indicators"])
        self.assertIsNotNone(out["indicators"]["vwap_20d"])
        self.assertGreater(out["indicators"]["vwap_20d"], 0)
        self.assertTrue(out["checklist"]["is_above_20_ema"])
        self.assertTrue(out["checklist"]["is_above_vwap_20d"])
        self.assertEqual(out["market_benchmark"]["nifty_status"], "Bullish (Above rising 20 EMA)")


if __name__ == "__main__":
    unittest.main()
