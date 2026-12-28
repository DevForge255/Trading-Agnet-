import sys
import threading
import time
import unittest
from pathlib import Path

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

from agent_assembler import run_batch_cycle


class FakeCompiledApp:
    """Thread-safe mock LangGraph app to verify parallel batch execution & state isolation."""

    def __init__(self, fail_ticker=None):
        self.fail_ticker = fail_ticker
        self.calls = []
        self._lock = threading.Lock()

    def invoke(self, state, config=None):
        ticker = state["ticker"]
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        time.sleep(0.02)  # Simulate brief network I/O

        with self._lock:
            self.calls.append({
                "ticker": ticker,
                "trade_active": state["trade_active"],
                "eval_active": state["eval_active"],
                "thread_id": thread_id,
            })

        if ticker == self.fail_ticker:
            raise RuntimeError(f"Simulated API failure for {ticker}")

        return {
            "ticker": ticker,
            "trade_active": state["trade_active"],
            "eval_active": state["eval_active"],
        }


class TestParallelBatchRunner(unittest.TestCase):
    def test_parallel_batch_runs_all_tickers_with_isolated_state_and_thread_ids(self):
        app = FakeCompiledApp()
        tickers = ["ETERNAL.NS", "ONGC.NS", "RELIANCE.NS", "TATASTEEL.NS"]

        results = run_batch_cycle(
            app,
            tickers=tickers,
            trade_active=True,
            eval_active=False,
            max_workers=4,
        )

        # All 4 tickers returned valid isolated states
        self.assertEqual(set(results.keys()), set(tickers))
        for t in tickers:
            self.assertEqual(results[t]["ticker"], t)
            self.assertTrue(results[t]["trade_active"])
            self.assertFalse(results[t]["eval_active"])

        # Each ticker received its own unique thread_id
        thread_ids = {c["ticker"]: c["thread_id"] for c in app.calls}
        for t in tickers:
            self.assertEqual(thread_ids[t], f"trade_stream_{t}")

    def test_parallel_batch_isolates_single_ticker_failure(self):
        app = FakeCompiledApp(fail_ticker="ONGC.NS")
        tickers = ["ETERNAL.NS", "ONGC.NS", "RELIANCE.NS"]

        results = run_batch_cycle(
            app,
            tickers=tickers,
            trade_active=False,
            eval_active=True,
            max_workers=3,
        )

        self.assertIsNone(results["ONGC.NS"])
        self.assertEqual(results["ETERNAL.NS"]["ticker"], "ETERNAL.NS")
        self.assertTrue(results["ETERNAL.NS"]["eval_active"])
        self.assertFalse(results["ETERNAL.NS"]["trade_active"])
        self.assertEqual(results["RELIANCE.NS"]["ticker"], "RELIANCE.NS")


if __name__ == "__main__":
    unittest.main()
