import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

from eval_node import WeeklyCriticOutput, eval_node


class TestEvalNodeFilteringAndMetrics(unittest.TestCase):
    @patch("eval_node.generate_weekly_critic_with_llm")
    def test_eval_node_evaluates_only_completed_trades_ignoring_incomplete_trade(self, mock_critic_llm):
        # Mock Weekly Critic LLM output
        mock_critic_llm.return_value = WeeklyCriticOutput(
            trajectory_status="PROFITABLE_TRAJECTORY",
            weekly_critic="Strong 2.0 profit factor across 2 completed trades with controlled stop-loss.",
            derived_rules_for_next_week=[
                "Continue scaling winners toward 4x ATR targets.",
                "Maintain strict 2x ATR stop-loss discipline.",
            ],
        )

        # Build intraday_decision list with:
        # - Trade 1 (COMPLETED - PROFIT: +₹1000)
        # - Trade 2 (COMPLETED - LOSS: -₹500)
        # - Trade 3 (INCOMPLETE / OPEN: must be ignored by eval_node)
        intraday_decisions = [
            # Trade 1: BUY (open record)
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-09 10:00:00",
                "trade_id": "trade-complete-1",
                "trade_complete": False,
                "trade_details": {
                    "buying_details": {"price": 400.0, "quantity": 50, "invested_capital": 20000.0},
                    "result": "OPEN",
                    "pnl_amount": 0.0,
                    "pnl_percentage": 0.0,
                },
                "decision": {"execution_decision": "BUY", "rationale_code": "Breakout buy"},
            },
            # Trade 1: SELL (completed profit)
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-09 14:00:00",
                "trade_id": "trade-complete-1",
                "trade_complete": True,
                "trade_details": {
                    "buying_details": {"price": 400.0, "quantity": 50, "invested_capital": 20000.0},
                    "selling_details": {"price": 420.0, "quantity": 50, "realized_proceeds": 21000.0},
                    "result": "PROFIT",
                    "pnl_amount": 1000.0,
                    "pnl_percentage": 5.0,
                },
                "decision": {"execution_decision": "SELL", "rationale_code": "Target hit"},
            },
            # Trade 2: BUY (open record)
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-10 10:15:00",
                "trade_id": "trade-complete-2",
                "trade_complete": False,
                "trade_details": {
                    "buying_details": {"price": 420.0, "quantity": 50, "invested_capital": 21000.0},
                    "result": "OPEN",
                    "pnl_amount": 0.0,
                    "pnl_percentage": 0.0,
                },
                "decision": {"execution_decision": "BUY", "rationale_code": "Continuation buy"},
            },
            # Trade 2: SELL (completed loss)
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-10 13:30:00",
                "trade_id": "trade-complete-2",
                "trade_complete": True,
                "trade_details": {
                    "buying_details": {"price": 420.0, "quantity": 50, "invested_capital": 21000.0},
                    "selling_details": {"price": 410.0, "quantity": 50, "realized_proceeds": 20500.0},
                    "result": "LOSS",
                    "pnl_amount": -500.0,
                    "pnl_percentage": -2.38,
                },
                "decision": {"execution_decision": "SELL", "rationale_code": "Stop-loss exit"},
            },
            # Trade 3: BUY + HOLD (INCOMPLETE / OPEN trade — should NOT be evaluated)
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-11 14:45:00",
                "trade_id": "trade-incomplete-3",
                "trade_complete": False,
                "trade_details": {
                    "buying_details": {"price": 405.0, "quantity": 49, "invested_capital": 19845.0},
                    "result": "OPEN",
                    "pnl_amount": 0.0,
                    "pnl_percentage": 0.0,
                },
                "decision": {"execution_decision": "HOLD", "rationale_code": "Still holding open position"},
            },
        ]

        state = {
            "ticker": "ETERNAL.NS",
            "intraday_decision": intraday_decisions,
            "weekly_eval": [],
        }

        # Act
        out = eval_node(state)
        eval_record = out["weekly_eval"][-1]

        # 1. Verify ONLY the 2 completed trades were passed to the LLM critic (incomplete trade excluded)
        mock_critic_llm.assert_called_once()
        passed_ticker, passed_metrics, passed_completed_trades = mock_critic_llm.call_args[0]
        passed_trade_ids = [t["trade_id"] for t in passed_completed_trades]

        self.assertEqual(passed_ticker, "ETERNAL.NS")
        self.assertEqual(len(passed_completed_trades), 2)
        self.assertEqual(passed_trade_ids, ["trade-complete-1", "trade-complete-2"])
        self.assertNotIn("trade-incomplete-3", passed_trade_ids)

        # 2. Verify quantitative metrics reflect ONLY the 2 completed trades
        metrics = eval_record["metrics"]
        self.assertEqual(eval_record["trades_evaluated_count"], 2)
        self.assertEqual(metrics["total_trades"], 2)
        self.assertEqual(metrics["winning_trades"], 1)
        self.assertEqual(metrics["losing_trades"], 1)
        self.assertEqual(metrics["win_rate"], 50.0)
        self.assertEqual(metrics["total_gross_profit"], 1000.0)
        self.assertEqual(metrics["total_gross_loss"], 500.0)
        self.assertEqual(metrics["profit_factor"], 2.0)
        self.assertEqual(metrics["net_pnl"], 500.0)

        # 3. Verify eval output payload structure
        self.assertEqual(eval_record["stock_name"], "ETERNAL.NS")
        self.assertEqual(eval_record["critic"]["trajectory_status"], "PROFITABLE_TRAJECTORY")
        self.assertEqual(len(eval_record["critic"]["derived_rules_for_next_week"]), 2)


if __name__ == "__main__":
    unittest.main()
