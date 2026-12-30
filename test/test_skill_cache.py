import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Add Agent directory to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Agent"))

import skill_cache
from llm_utils import load_skill_prompt


class FakeRedisPipeline:
    def __init__(self, store):
        self._store = store
        self._ops = []

    def set(self, key, value):
        self._ops.append((key, value))
        return self

    def execute(self):
        for k, v in self._ops:
            self._store[k] = v
        return [True] * len(self._ops)


class FakeRedisClient:
    def __init__(self):
        self.store = {}
        self.get_calls = []

    def ping(self):
        return True

    def pipeline(self):
        return FakeRedisPipeline(self.store)

    def set(self, key, value):
        self.store[key] = value
        return True

    def get(self, key):
        self.get_calls.append(key)
        return self.store.get(key)

    def keys(self, pattern="*"):
        prefix = pattern.rstrip("*")
        return [k for k in self.store if k.startswith(prefix)]


class TestRedisSkillCache(unittest.TestCase):
    def test_init_skill_cache_preloads_all_skills_into_redis_kv_pairs(self):
        fake_redis = FakeRedisClient()
        summary = skill_cache.init_skill_cache(redis_client=fake_redis)

        self.assertEqual(summary["backend"], "redis")
        self.assertGreaterEqual(summary["cached_count"], 4)
        self.assertIn("skill:skill_3_execution_decision_engine.md", fake_redis.store)
        self.assertIn("skill:skill_2_end_of_day_tactical_context_analysis.md", fake_redis.store)

        # Verify load_skill_prompt fetches directly from Redis without hitting disk
        content = load_skill_prompt("skill_3_execution_decision_engine.md")
        self.assertIn("20 EMA", content)
        self.assertIn("skill:skill_3_execution_decision_engine.md", fake_redis.get_calls)

        # Verify list_cached_skills lists all cached keys without prefix
        listed = skill_cache.list_cached_skills()
        self.assertIn("skill_3_execution_decision_engine.md", listed)

    def test_init_skill_cache_supports_nested_skill_subdirectories(self):
        fake_redis = FakeRedisClient()
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "intraday").mkdir()
            (base / "intraday" / "bearish_defensive.md").write_text("# Bearish Skill", encoding="utf-8")
            (base / "intraday" / "momentum_breakout.md").write_text("# Momentum Skill", encoding="utf-8")

            summary = skill_cache.init_skill_cache(skills_dir=base, redis_client=fake_redis)
            self.assertEqual(summary["cached_count"], 2)
            self.assertEqual(
                skill_cache.get_skill_from_cache("intraday/bearish_defensive.md", skills_dir=base),
                "# Bearish Skill",
            )

    @patch("skill_cache._connect_redis", return_value=None)
    def test_graceful_memory_fallback_when_redis_unavailable(self, _mock_conn):
        summary = skill_cache.init_skill_cache()
        self.assertEqual(summary["backend"], "memory_fallback")
        self.assertGreaterEqual(summary["cached_count"], 4)
        content = skill_cache.get_skill_from_cache("skill_2_end_of_day_tactical_context_analysis.md")
        self.assertIn("20 EMA", content)


if __name__ == "__main__":
    unittest.main()
