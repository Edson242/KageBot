import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from brain import Scan, State
from build_bots import build_bot
from league import new_brain, new_model
from nemesis import VectorNeighbors
from performance import CachedNeighbors, PERF_STYLES, PerformanceBrain
from predator import CHAMPION_PROFILES


def selfstate(tick=1, count=1, heat=0):
    return State(400, 300, 0, 0, tick, 100, 0, 0, heat, count)


class PerformanceTests(unittest.TestCase):
    def test_factory_and_styles(self):
        for style in PERF_STYLES:
            b = new_brain(style, 800, 600, model=new_model(style), seed=7)
            self.assertIsInstance(b, PerformanceBrain)
            a = b.step(selfstate(), budget_ms=3)
            self.assertTrue(-10 <= a.turn <= 10 and -20 <= a.gun <= 20 and abs(a.radar) <= 45)
            self.assertTrue(-8 <= a.speed <= 8 and 0 <= a.fire <= 3)

    def test_observe_once_per_tick(self):
        b = new_brain("PerfBalanced", 800, 600, seed=7)
        s = selfstate()
        b.observe_self(s)
        b.step(s, budget_ms=3)
        self.assertEqual(b.model.stats["perf_duplicate_observe_avoided"], 1)
        self.assertEqual(len(b.positions), 1)

    def test_power_limits_and_enemy_energy(self):
        b = new_brain("PerfFire", 800, 600, seed=7)
        s = selfstate(count=4)
        scan = Scan(530, 340, 90, 5, 1, 9, 12)
        b.scan(scan, s)
        b.step(s, budget_ms=7)
        e = b.enemies[12]
        p = b._power_choice(s, e)
        self.assertTrue(p is None or 0.1 <= p <= 1.311151)
        self.assertTrue(p is None or math.isfinite(p))

    def test_power_when_low_energy(self):
        b = new_brain("PerfBalanced", 800, 600)
        s = State(400, 300, 0, 0, 1, 0.19, 0, 0, 0, 1)
        b.scan(Scan(510, 310, 90, 5, 1, 70, 6), s)
        p = b._power_choice(s, b.enemies[6])
        self.assertIsNone(p)

    def test_knn_histories_are_bounded(self):
        n = CachedNeighbors(capacity=32)
        x = (0.5,) * 8
        for i in range(60):
            n.add("enemy", x, (i % 31) / 15 - 1)
        self.assertEqual(len(n.data["enemy"]), 32)
        vals, size = n.density("enemy", x)
        self.assertEqual(size, 32)
        self.assertEqual(len(vals), 31)
        self.assertTrue(all(math.isfinite(v) and v >= 0 for v in vals))

    def test_knn_comparable_to_predecessor(self):
        fast = CachedNeighbors()
        old = VectorNeighbors()
        for i in range(68):
            x = tuple((i * j % 23) / 23 for j in range(1, 9))
            gf = (i % 31) / 15 - 1
            fast.add("x", x, gf)
            old.add("x", x, gf)
        f, _ = fast.density("x", (0.3,) * 8)
        o, _ = old.density("x", (0.3,) * 8)
        self.assertLess(max(abs(a - b) for a, b in zip(f, o)), 0.04)

    def test_budget_fallback_does_not_disable_actions(self):
        b = new_brain("PerfBalanced", 800, 600, seed=1)
        s = selfstate()
        b.scan(Scan(550, 300, 90, 6, 1, 100, 1), s)
        a = b.step(s, budget_ms=0.1)
        self.assertTrue(-10 <= a.turn <= 10 and abs(a.radar) <= 45)

    def test_mode_switch_hybrid(self):
        profiles = {m: dict(CHAMPION_PROFILES[m]) for m in ("duel", "melee")}
        profiles["styles"] = {"duel": "PerfFire", "melee": "PerfBudget"}
        b = new_brain("PerfHybrid", 800, 600, profiles=profiles)
        b.step(selfstate(count=1))
        self.assertIn("power", b.perf_flags)
        b.step(selfstate(tick=2, count=4))
        self.assertIn("movement", b.perf_flags)
        self.assertNotIn("power", b.perf_flags)

    def test_export_bot_contains_performance_module(self):
        with tempfile.TemporaryDirectory() as d:
            p = build_bot(d, "KageBotPerfBalanced", "PerfBalanced", CHAMPION_PROFILES)
            self.assertTrue((p / "performance.py").is_file())
            self.assertTrue((p / "KageBotPerfBalanced.json").is_file())
            self.assertIn("3.2.0", (p / "KageBotPerfBalanced.json").read_text())


if __name__ == "__main__":
    unittest.main()
