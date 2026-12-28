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
        confidence_score=0.85,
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
            "projected_rvol": 1.6,
            "atr_14": 10.0,
            "is_green_candle": True,
        },
        "intraday_decision": previous_decisions or [],
    }


class TestBuyThenSell(unittest.TestCase):
    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_buy_then_sell_profit(self, mock_llm):
        # 1. BUY at ₹400 with SL ₹380 (distance ₹20 -> qty = int(1000/20) = 50)
        mock_llm.return_value = make_fake_decision("BUY", price=400.0, sl=380.0, tp=440.0)
        out_buy = intraday_decision_node(make_state(price=400.0, timestamp="2026-12-11 10:00:00"))
        buy_rec = out_buy["intraday_decision"][-1]

        self.assertFalse(buy_rec["trade_complete"])
        self.assertIsNotNone(buy_rec["trade_id"])
        self.assertEqual(buy_rec["trade_details"]["result"], "OPEN")
        self.assertEqual(buy_rec["trade_details"]["buying_details"]["price"], 400.0)
        self.assertEqual(buy_rec["trade_details"]["buying_details"]["quantity"], 50)
        self.assertEqual(buy_rec["trade_details"]["buying_details"]["invested_capital"], 20000.0)

        # 2. SELL at ₹420 -> Profit of ₹20/share * 50 = ₹1000 (+5.0%)
        mock_llm.return_value = make_fake_decision("SELL", price=420.0, sl=380.0, tp=440.0)
        out_sell = intraday_decision_node(
            make_state(
                price=420.0,
                timestamp="2026-12-11 11:15:00",
                previous_decisions=out_buy["intraday_decision"],
            )
        )
        sell_rec = out_sell["intraday_decision"][-1]

        self.assertTrue(sell_rec["trade_complete"])
        self.assertEqual(sell_rec["trade_id"], buy_rec["trade_id"])
        self.assertEqual(sell_rec["trade_details"]["result"], "PROFIT")
        self.assertEqual(sell_rec["trade_details"]["pnl_amount"], 1000.0)
        self.assertEqual(sell_rec["trade_details"]["pnl_percentage"], 5.0)
        self.assertEqual(sell_rec["trade_details"]["selling_details"]["price"], 420.0)
        self.assertEqual(sell_rec["trade_details"]["selling_details"]["realized_proceeds"], 21000.0)

    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_buy_then_sell_loss(self, mock_llm):
        # 1. BUY at ₹400 with SL ₹380 -> qty = 50
        mock_llm.return_value = make_fake_decision("BUY", price=400.0, sl=380.0, tp=440.0)
        out_buy = intraday_decision_node(make_state(price=400.0, timestamp="2026-12-11 10:00:00"))
        buy_rec = out_buy["intraday_decision"][-1]

        # 2. SELL at ₹380 -> Loss of -₹20/share * 50 = -₹1000 (-5.0%)
        mock_llm.return_value = make_fake_decision("SELL", price=380.0, sl=380.0, tp=440.0)
        out_sell = intraday_decision_node(
            make_state(
                price=380.0,
                timestamp="2026-12-11 11:30:00",
                previous_decisions=out_buy["intraday_decision"],
            )
        )
        sell_rec = out_sell["intraday_decision"][-1]

        self.assertTrue(sell_rec["trade_complete"])
        self.assertEqual(sell_rec["trade_id"], buy_rec["trade_id"])
        self.assertEqual(sell_rec["trade_details"]["result"], "LOSS")
        self.assertEqual(sell_rec["trade_details"]["pnl_amount"], -1000.0)
        self.assertEqual(sell_rec["trade_details"]["pnl_percentage"], -5.0)
        self.assertEqual(sell_rec["trade_details"]["selling_details"]["price"], 380.0)
        self.assertEqual(sell_rec["trade_details"]["selling_details"]["realized_proceeds"], 19000.0)


if __name__ == "__main__":
    unittest.main()
