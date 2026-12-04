from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from brain import Scan, State
from evolution import Neighbors
from league import new_brain, new_model
from nemesis import NEMESIS_FLAGS, NemesisBrain, VectorNeighbors
from predator import CHAMPION_PROFILES


class NemesisTests(unittest.TestCase):
    def state(self, tick=40, count=1, gun=0, heat=0):
        return State(150, 180, 15, 4, tick, 100, gun, 10, heat, count)

    def test_vector_matches_reference(self):
        rng = random.Random(104)
        reference = Neighbors()
        candidate = VectorNeighbors()
        q = tuple(rng.random() for _ in range(8))
        for _ in range(110):
            f = tuple(rng.uniform(-1, 1) for _ in range(8))
            gf = rng.uniform(-1, 1)
            reference.add("op", f, gf)
            candidate.add("op", f, gf)
        ref, n = reference.density("op", q)
        got, m = candidate.density("op", q)
        self.assertEqual(n, m)
        self.assertLess(max(abs(a - b) for a, b in zip(ref, got)), 1e-9)

    def test_vector_cache_invalidation(self):
        obj = VectorNeighbors(capacity=9)
        key = "op"
        f = (0.0,) * 8
        for _ in range(8):
            obj.add(key, f, 0.2)
        first = obj.density(key, f)[0]
        for _ in range(4):
            obj.add(key, f, -0.75)
        second = obj.density(key, f)[0]
        self.assertNotEqual(first, second)
        self.assertEqual(len(obj.data[key]), 9)

    def test_short_knn(self):
        self.assertIsNone(VectorNeighbors().density("op", (0,) * 8))

    def test_probability_bayes(self):
        p = NemesisBrain.probability
        self.assertAlmostEqual(p(0.25, 0, 0), 0.25)
        self.assertGreater(p(0.25, 9, 10), p(0.25, 1, 10))
        self.assertGreaterEqual(p(0.25, 0, 100), 0.02)

    def test_all_brains_physically_bounded(self):
        for mode in list(NEMESIS_FLAGS) + ["NemesisHybrid"]:
            profiles = None
            if mode == "NemesisHybrid":
                profiles = {k: v.copy() for k, v in CHAMPION_PROFILES.items()}
                profiles["styles"] = {"duel": "NemesisAim", "melee": "NemesisDefense"}
            brain = new_brain(mode, 800, 600, model=new_model(mode), profiles=profiles, seed=7)
            s = self.state(count=4)
            brain.observe_self(s)
            brain.scan(Scan(320, 275, 35, 8, s.tick, 100, 6), s)
            action = brain.step(s, budget_ms=5)
            self.assertLessEqual(abs(action.turn), 10)
            self.assertLessEqual(abs(action.speed), 8)
            self.assertLessEqual(abs(action.gun), 20)
            self.assertLessEqual(abs(action.radar), 45)
            self.assertTrue(0 <= action.fire <= 3)

    def test_hybrid_mode_switch(self):
        profiles = {k: v.copy() for k, v in CHAMPION_PROFILES.items()}
        profiles["styles"] = {"duel": "NemesisAim", "melee": "NemesisMelee"}
        brain = new_brain("NemesisHybrid", 800, 600, profiles=profiles)
        brain.observe_self(self.state(count=1))
        self.assertIn("aim", brain.nemesis_flags)
        brain.observe_self(self.state(tick=41, count=3))
        self.assertIn("beam", brain.nemesis_flags)
        self.assertNotIn("aim", brain.nemesis_flags)

    def test_invalid_hybrid_style(self):
        profiles = {k: v.copy() for k, v in CHAMPION_PROFILES.items()}
        profiles["styles"] = {"duel": "Predator", "melee": "NemesisFull"}
        with self.assertRaises(ValueError):
            new_brain("NemesisHybrid", 800, 600, profiles=profiles)

    def test_fire_feedback_real_bullets(self):
        brain = new_brain("NemesisAim", 800, 600, model=new_model("NemesisAim"), seed=7)
        state = self.state()
        brain.observe_self(state)
        brain.scan(Scan(320, 180, 80, 5, state.tick, 90, 6), state)
        brain.pending_nemesis_shot = ("duel", 1, 3, (6, 1, 1, 0, "duel"), "knn")
        brain.pending_aim = (6, "duel", 0, 1, (0.0,) * 8, (6, 1, 1, 0, "duel"))
        brain.last_fire_model = "knn"
        brain.confirmed_fire(state.p, state.tick, 2.0, 15.0, bullet_id=1001)
        self.assertIn(1001, brain.model.pending_power)
        brain.bullet_result(1001, True)
        self.assertEqual(brain.model.power_stats[("duel", 1, 3)], [1.0, 1.0])
        self.assertEqual(brain.model.arm_stats[("duel", 1, "knn")], [1.0, 1.0])
        self.assertNotIn(1001, brain.model.pending_power)

    def test_budget_fallback(self):
        brain = new_brain("NemesisDefense", 800, 600, model=new_model("NemesisDefense"), seed=7)
        state = self.state(count=3)
        brain.observe_self(state)
        brain.scan(Scan(320, 220, 40, 5, state.tick, 90, 6), state)
        a = type("A", (), {"turn": 0, "speed": 0, "mode": "SEARCH"})()
        brain.movement(state, brain.enemies[6], a, deadline=0)
        self.assertGreater(brain.model.stats["nemesis_budget_fallback"], 0)
        self.assertLessEqual(abs(a.turn), 10)

    def test_deterministic_without_wall_budget(self):
        from simulator import battle

        a = battle(["NemesisAim", "GhostBot"], 99, max_ticks=65)
        b = battle(["NemesisAim", "GhostBot"], 99, max_ticks=65)
        for key in ("score", "hits", "shots", "energy", "share", "ticks"):
            self.assertEqual(a[key], b[key])

    def test_planned_rounds(self):
        from nemesis_lab import planned_rounds

        self.assertEqual(planned_rounds("smoke"), 66)
        self.assertGreater(planned_rounds("intensive"), planned_rounds("standard"))


if __name__ == "__main__":
    unittest.main()
