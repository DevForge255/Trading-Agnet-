import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

from intraday_execution_node import (
    ExecutionParameters,
    IntradayDecisionOutput,
    intraday_decision_node,
)


def make_fake_decision(command: str, price: float, sl: float = 380.0, tp: float = 440.0):
    return IntradayDecisionOutput(
        execution_decision=command,
        confidence_score=0.82,
        setup_classification="ARCHETYPE_B_INSTITUTIONAL_BREAKOUT",
        execution_parameters=ExecutionParameters(
            order_type="MARKET",
            target_entry_price=price,
            hard_stop_loss=sl,
            take_profit_target=tp,
            risk_reward_ratio="1:2",
        ),
        rationale_code=f"Mock {command} signal at ₹{price}",
    )


def make_state(price: float, timestamp: str, previous_decisions=None):
    return {
        "ticker": "ETERNAL.NS",
        "intraday_stock_data": {
            "stock": "ETERNAL.NS",
            "timestamp": timestamp,
            "live_price": price,
            "ema_20": 395.0,
            "projected_rvol": 1.5,
            "atr_14": 10.0,
            "is_green_candle": True,
        },
        "intraday_decision": previous_decisions or [],
    }


class TestSequentialTradesLifecycle(unittest.TestCase):
    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_buy_sell_wait_buy_sell_generates_new_trade_id_and_completes(self, mock_llm):
        # -------- TRADE 1: BUY --------
        mock_llm.return_value = make_fake_decision("BUY", price=400.0, sl=380.0, tp=440.0)
        out_1_buy = intraday_decision_node(make_state(price=400.0, timestamp="2026-12-11 09:45:00"))
        rec_1_buy = out_1_buy["intraday_decision"][-1]
        trade_id_1 = rec_1_buy["trade_id"]

        self.assertIsNotNone(trade_id_1)
        self.assertFalse(rec_1_buy["trade_complete"])
        self.assertEqual(rec_1_buy["trade_details"]["result"], "OPEN")

        # -------- TRADE 1: SELL (PROFIT) --------
        mock_llm.return_value = make_fake_decision("SELL", price=416.0, sl=380.0, tp=440.0)
        out_1_sell = intraday_decision_node(
            make_state(
                price=416.0,
                timestamp="2026-12-11 10:30:00",
                previous_decisions=out_1_buy["intraday_decision"],
            )
        )
        rec_1_sell = out_1_sell["intraday_decision"][-1]

        self.assertTrue(rec_1_sell["trade_complete"])
        self.assertEqual(rec_1_sell["trade_id"], trade_id_1)
        self.assertEqual(rec_1_sell["trade_details"]["result"], "PROFIT")
        self.assertEqual(rec_1_sell["trade_details"]["pnl_amount"], 800.0)  # (416-400) * 50

        # -------- WAIT (FLAT) --------
        mock_llm.return_value = make_fake_decision("WAIT", price=412.0, sl=392.0, tp=452.0)
        out_wait = intraday_decision_node(
            make_state(
                price=412.0,
                timestamp="2026-12-11 11:00:00",
                previous_decisions=out_1_sell["intraday_decision"],
            )
        )
        rec_wait = out_wait["intraday_decision"][-1]

        self.assertTrue(rec_wait["trade_complete"])
        self.assertIsNone(rec_wait["trade_id"])
        self.assertEqual(rec_wait["trade_details"], {})

        # -------- TRADE 2: BUY (NEW TRADE ID) --------
        mock_llm.return_value = make_fake_decision("BUY", price=420.0, sl=400.0, tp=460.0)
        out_2_buy = intraday_decision_node(
            make_state(
                price=420.0,
                timestamp="2026-12-11 12:15:00",
                previous_decisions=out_wait["intraday_decision"],
            )
        )
        rec_2_buy = out_2_buy["intraday_decision"][-1]
        trade_id_2 = rec_2_buy["trade_id"]

        self.assertIsNotNone(trade_id_2)
        self.assertNotEqual(trade_id_2, trade_id_1)  # Must generate a brand new UUID
        self.assertFalse(rec_2_buy["trade_complete"])
        self.assertEqual(rec_2_buy["trade_details"]["result"], "OPEN")
        self.assertEqual(rec_2_buy["trade_details"]["buying_details"]["price"], 420.0)
        self.assertNotIn("selling_details", rec_2_buy["trade_details"])

        # -------- TRADE 2: SELL (LOSS) --------
        mock_llm.return_value = make_fake_decision("SELL", price=410.0, sl=400.0, tp=460.0)
        out_2_sell = intraday_decision_node(
            make_state(
                price=410.0,
                timestamp="2026-12-11 13:30:00",
                previous_decisions=out_2_buy["intraday_decision"],
            )
        )
        rec_2_sell = out_2_sell["intraday_decision"][-1]

        self.assertTrue(rec_2_sell["trade_complete"])
        self.assertEqual(rec_2_sell["trade_id"], trade_id_2)
        self.assertEqual(rec_2_sell["trade_details"]["result"], "LOSS")
        self.assertEqual(rec_2_sell["trade_details"]["pnl_amount"], -500.0)  # (410-420) * 50
        self.assertEqual(rec_2_sell["trade_details"]["pnl_percentage"], -2.38)
        self.assertEqual(rec_2_sell["trade_details"]["selling_details"]["price"], 410.0)

        # Total 5 decision records accumulated cleanly in state
        self.assertEqual(len(out_2_sell["intraday_decision"]), 5)


if __name__ == "__main__":
    unittest.main()
