import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

import skill_cache
from agent_assembler import build_trading_agent_graph
from intraday_execution_node import (
    ExecutionParameters,
    IntradayDecisionOutput,
    build_fused_intraday_system_prompt,
    intraday_decision_node,
)
from skill_router_node import (
    BASE_INTRADAY_SKILL,
    SkillRouterOutput,
    skill_router_node,
)
from test_skill_cache import FakeRedisClient


def _sample_intraday_state():
    return {
        "ticker": "ETERNAL.NS",
        "trade_active": True,
        "eval_active": False,
        "intraday_stock_data": {
            "stock": "ETERNAL.NS",
            "timestamp": "2026-12-28 11:15:00",
            "live_price": 398.5,
            "today_open": 405.0,
            "candle_15m": {"open": 400.0, "high": 400.5, "low": 398.0, "close": 398.5, "volume": 150000},
            "ema_20": 403.2,
            "vwap": 402.8,
            "is_above_vwap": False,
            "projected_rvol": 1.65,
            "atr_14": 10.5,
            "is_green_candle": False,
            "market_benchmark": {
                "index": "^NSEI",
                "timeframe": "15m",
                "nifty_close": 23800.0,
                "nifty_ema_20": 23920.0,
                "nifty_status": "Bearish (Below falling 20 EMA)",
            },
        },
        "intraday_decision": [],
    }


class TestSkillRouterPipeline(unittest.TestCase):
    @patch("skill_router_node.route_skill_with_llm")
    def test_router_selects_skill_and_intraday_fuses_from_redis(self, mock_router_llm):
        # 1. Preload all skills (including skills/intraday/*.md) into fake Redis
        fake_redis = FakeRedisClient()
        init_res = skill_cache.init_skill_cache(redis_client=fake_redis)
        self.assertIn("skill:intraday/bearish_defensive.md", fake_redis.store)
        self.assertGreaterEqual(init_res["cached_count"], 9)

        # 2. Run skill_router_node -> selects bearish_defensive.md with why_cause
        mock_router_llm.return_value = SkillRouterOutput(
            selected_skill="intraday/bearish_defensive.md",
            why_cause="Nifty 50 is bearish and price is below both falling 20 EMA and VWAP.",
        )
        state = _sample_intraday_state()
        routed = skill_router_node(state)

        self.assertEqual(routed["selected_skill"], "intraday/bearish_defensive.md")
        self.assertFalse(routed["skill_router_fallback"])
        self.assertIn("Nifty 50 is bearish", routed["skill_router_why"])

        # 3. Verify Redis lookup & prompt fusion
        fused_prompt = build_fused_intraday_system_prompt(
            selected_skill=routed["selected_skill"],
            skill_router_why=routed["skill_router_why"],
        )
        self.assertIn("skill:intraday/bearish_defensive.md", fake_redis.get_calls)
        self.assertIn("BEARISH & DEFENSIVE PLAYBOOK", fused_prompt)
        self.assertIn("Nifty 50 is bearish", fused_prompt)
        self.assertIn("Contextual Intraday Trading Philosophy", fused_prompt)

    @patch("skill_router_node.route_skill_with_llm")
    def test_router_timeout_falls_back_to_base_skill(self, mock_router_llm):
        mock_router_llm.side_effect = TimeoutError("Router LLM timed out after 6.0s")
        state = _sample_intraday_state()

        routed = skill_router_node(state)
        self.assertEqual(routed["selected_skill"], BASE_INTRADAY_SKILL)
        self.assertTrue(routed["skill_router_fallback"])
        self.assertIn("Fallback", routed["skill_router_why"])

    @patch("skill_router_node.route_skill_with_llm")
    def test_router_unknown_skill_falls_back_to_base_skill(self, mock_router_llm):
        mock_router_llm.return_value = SkillRouterOutput(
            selected_skill="intraday/non_existent_skill.md",
            why_cause="Hallucinated skill name",
        )
        state = _sample_intraday_state()

        routed = skill_router_node(state)
        self.assertEqual(routed["selected_skill"], BASE_INTRADAY_SKILL)
        self.assertTrue(routed["skill_router_fallback"])

    @patch("intraday_execution_node.analyze_intraday_execution_with_llm")
    def test_intraday_node_records_selected_skill_and_why_in_state(self, mock_intraday_llm):
        mock_intraday_llm.return_value = IntradayDecisionOutput(
            execution_decision="WAIT",
            confidence_score=0.9,
            setup_classification="ARCHETYPE_C_TRAP_BREAKDOWN",
            execution_parameters=ExecutionParameters(
                order_type="MARKET",
                target_entry_price=398.5,
                hard_stop_loss=377.5,
                take_profit_target=440.5,
                risk_reward_ratio="1:2",
            ),
            rationale_code="Bearish Nifty and price below VWAP/20 EMA; waiting.",
        )
        state = _sample_intraday_state()
        state["selected_skill"] = "intraday/bearish_defensive.md"
        state["skill_router_why"] = "Bearish index and below VWAP."

        out = intraday_decision_node(state)
        rec = out["intraday_decision"][-1]
        self.assertEqual(rec["selected_skill"], "intraday/bearish_defensive.md")
        self.assertEqual(rec["skill_router_why"], "Bearish index and below VWAP.")

    def test_graph_topology_includes_skill_router_before_intraday_decision(self):
        app = build_trading_agent_graph()
        g = app.get_graph()
        self.assertIn("skill_router", g.nodes)
        edges = {(e.source, e.target) for e in g.edges}
        self.assertIn(("calculate_indicators", "skill_router"), edges)
        self.assertIn(("skill_router", "intraday_decision"), edges)
        self.assertIn(("calculate_indicators", "eod_decision"), edges)


if __name__ == "__main__":
    unittest.main()
