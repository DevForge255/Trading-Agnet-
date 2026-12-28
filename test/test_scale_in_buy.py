import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

from intraday_execution_node import (
    ExecutionParameters,
    IntradayDecisionOutput,
    MAX_BUY_TRANCHES,
    MAX_POSITION_CAPITAL,
    intraday_decision_node,
)


def make_fake_decision(command: str, price: float, sl: float, tp: float):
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
        rationale_code=f"Mock {command} at ₹{price}",
    )


def make_state(price: float, timestamp: str, previous_decisions=None):
    return {
        "ticker": "ETERNAL.NS",
        "intraday_stock_data": {
            "stock": "ETERNAL.NS",
            "timestamp": timestamp,
            "live_price": price,
            "ema_20": 395.0,
            "projected_rvol": 2.1,
            "atr_14": 10.0,
            "is_green_candle": True,
        },
        "intraday_decision": previous_decisions or [],
    }


class TestScaleInBuySameTrade(unittest.TestCase):
    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_scale_in_updates_average_price_quantity_additions_and_sell_pnl(self, mock_llm):
        # 1. Initial BUY: ₹400, SL ₹380 -> distance ₹20 -> qty = 50, invested = ₹20,000
        mock_llm.return_value = make_fake_decision("BUY", price=400.0, sl=380.0, tp=440.0)
        out_1 = intraday_decision_node(make_state(price=400.0, timestamp="2026-12-14 10:00:00"))
        rec_1 = out_1["intraday_decision"][-1]
        trade_id = rec_1["trade_id"]

        self.assertFalse(rec_1["trade_complete"])
        self.assertEqual(len(rec_1["trade_details"]["buying_details"]["additions"]), 1)
        self.assertEqual(rec_1["trade_details"]["buying_details"]["last_added_timestamp"], "2026-12-14 10:00:00")

        # 2. Scale-in BUY on same OPEN trade: ₹420, SL ₹400 -> distance ₹20 -> add_qty = 50, add_invested = ₹21,000
        #    Expected consolidated: qty = 100, invested = ₹41,000, avg_price = ₹410.0, SL trailed up to ₹400.0
        mock_llm.return_value = make_fake_decision("BUY", price=420.0, sl=400.0, tp=460.0)
        out_2 = intraday_decision_node(
            make_state(
                price=420.0,
                timestamp="2026-12-14 15:15:00",
                previous_decisions=out_1["intraday_decision"],
            )
        )
        rec_2 = out_2["intraday_decision"][-1]
        buy_2 = rec_2["trade_details"]["buying_details"]

        self.assertFalse(rec_2["trade_complete"])
        self.assertEqual(rec_2["trade_id"], trade_id)  # Same trade ID preserved!
        self.assertEqual(buy_2["quantity"], 100)
        self.assertEqual(buy_2["invested_capital"], 41000.0)
        self.assertEqual(buy_2["price"], 410.0)
        self.assertEqual(buy_2["timestamp"], "2026-12-14 10:00:00")  # Original entry preserved
        self.assertEqual(buy_2["last_added_timestamp"], "2026-12-14 15:15:00")
        self.assertEqual(len(buy_2["additions"]), 2)
        self.assertEqual(buy_2["hard_stop_loss"], 400.0)  # Trailed upward from 380 -> 400
        self.assertEqual(buy_2["take_profit_target"], 460.0)

        # 3. SELL consolidated position at ₹430 -> Profit = (430 - 410) * 100 = ₹2,000 (+4.88%)
        mock_llm.return_value = make_fake_decision("SELL", price=430.0, sl=400.0, tp=460.0)
        out_3 = intraday_decision_node(
            make_state(
                price=430.0,
                timestamp="2026-12-15 11:00:00",
                previous_decisions=out_2["intraday_decision"],
            )
        )
        rec_3 = out_3["intraday_decision"][-1]

        self.assertTrue(rec_3["trade_complete"])
        self.assertEqual(rec_3["trade_id"], trade_id)
        self.assertEqual(rec_3["trade_details"]["result"], "PROFIT")
        self.assertEqual(rec_3["trade_details"]["pnl_amount"], 2000.0)
        self.assertEqual(rec_3["trade_details"]["pnl_percentage"], 4.88)
        self.assertEqual(rec_3["trade_details"]["selling_details"]["quantity"], 100)
        self.assertEqual(rec_3["trade_details"]["selling_details"]["realized_proceeds"], 43000.0)

    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_scale_in_backward_compatible_with_legacy_open_trade_and_respects_caps(self, mock_llm):
        # Legacy open trade (like existing Dec 9 ETERNAL.NS record without 'additions' or 'last_added_timestamp')
        legacy_open_record = [
            {
                "stock_name": "ETERNAL.NS",
                "timestamp": "2026-12-09 14:45:00",
                "trade_id": "legacy-trade-id",
                "trade_complete": False,
                "trade_details": {
                    "buying_details": {
                        "price": 400.0,
                        "quantity": 50,
                        "invested_capital": 20000.0,
                        "timestamp": "2026-12-09 14:45:00",
                        "order_type": "MARKET",
                        "hard_stop_loss": 385.0,
                        "take_profit_target": 440.0,
                        "risk_reward_ratio": "1:2",
                    },
                    "result": "OPEN",
                    "pnl_amount": 0.0,
                    "pnl_percentage": 0.0,
                },
                "decision": {"execution_decision": "BUY"},
            }
        ]

        # Tranche #2: BUY @ ₹410 with lower SL ₹380 (SL must stay at 385, never loosen!)
        mock_llm.return_value = make_fake_decision("BUY", price=410.0, sl=380.0, tp=450.0)
        out_2 = intraday_decision_node(
            make_state(price=410.0, timestamp="2026-12-14 15:15:00", previous_decisions=legacy_open_record)
        )
        buy_2 = out_2["intraday_decision"][-1]["trade_details"]["buying_details"]
        self.assertEqual(len(buy_2["additions"]), 2)
        self.assertEqual(buy_2["hard_stop_loss"], 385.0)  # Did NOT loosen to 380

        # Tranche #3: BUY @ ₹415 -> hits MAX_BUY_TRANCHES (3) and stays <= MAX_POSITION_CAPITAL
        mock_llm.return_value = make_fake_decision("BUY", price=415.0, sl=395.0, tp=455.0)
        out_3 = intraday_decision_node(
            make_state(price=415.0, timestamp="2026-12-15 10:00:00", previous_decisions=out_2["intraday_decision"])
        )
        buy_3 = out_3["intraday_decision"][-1]["trade_details"]["buying_details"]
        self.assertEqual(len(buy_3["additions"]), MAX_BUY_TRANCHES)
        self.assertLessEqual(buy_3["invested_capital"], MAX_POSITION_CAPITAL)

        # Tranche #4 attempt: must be skipped by MAX_BUY_TRANCHES cap (qty & invested unchanged)
        mock_llm.return_value = make_fake_decision("BUY", price=420.0, sl=400.0, tp=460.0)
        out_4 = intraday_decision_node(
            make_state(price=420.0, timestamp="2026-12-15 10:15:00", previous_decisions=out_3["intraday_decision"])
        )
        buy_4 = out_4["intraday_decision"][-1]["trade_details"]["buying_details"]
        self.assertEqual(len(buy_4["additions"]), MAX_BUY_TRANCHES)
        self.assertEqual(buy_4["quantity"], buy_3["quantity"])
        self.assertEqual(buy_4["invested_capital"], buy_3["invested_capital"])


if __name__ == "__main__":
    unittest.main()
