from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from build_bots import build_all
from evolution import *
from league import *
from simulator import battle
from train import seeds_for, settings_for


def state(t=0, count=1, x=400, y=300, heat=0):
    return State(x, y, 0, 0, t, 100, 0, 0, heat, count)


class EvolutionTests(unittest.TestCase):
    def test_profile_switch(self):
        b = EvolutionBrain(800, 600, profiles={"duel": {"orbit_distance": 210}, "melee": {"orbit_distance": 340}})
        b.observe_self(state())
        self.assertEqual(b.params["orbit_distance"], 210)
        b.observe_self(state(1, 4))
        self.assertEqual(b.params["orbit_distance"], 340)
        b.observe_self(state(2))
        self.assertEqual(b.params["orbit_distance"], 210)

    def test_invalid_profile(self):
        for v in (float("nan"), 99, True):
            with self.assertRaises(ValueError):
                profile_config({"duel": {"wave_weight": v}})

    def test_knn_locality_and_memory(self):
        n = Neighbors(32)
        a = (0.0,) * 8
        b = (1.0,) * 8
        for _ in range(18):
            n.add(1, a, -0.7)
            n.add(1, b, 0.7)
        self.assertEqual(len(n.data[1]), 32)
        self.assertLess(max(range(31), key=lambda i: n.density(1, a)[0][i]), 9)
        self.assertGreater(max(range(31), key=lambda i: n.density(1, b)[0][i]), 22)
        self.assertIsNone(n.density(2, a))

    def test_knn_from_virtual_crossings(self):
        b = EvolutionBrain(800, 600, seed=7)
        for t in range(100):
            s = state(t)
            b.observe_self(s)
            b.scan(Scan(525, 300, 0, 0, t, 100, 1), s)
            b.step(s)
        self.assertGreater(b.model.stats["knn_samples"], 7)
        aims, *_ = b.aims(state(101), b.enemies[1], 1.8, (400, 300))
        self.assertIn("knn", aims)

    def test_confirmed_hit_learning(self):
        b = EvolutionBrain(800, 600, seed=2)
        s = state()
        b.observe_self(s)
        b.scan(Scan(100, 300, 0, 0, 0, 100, 1), s)
        s = state(1)
        b.observe_self(s)
        b.scan(Scan(100, 300, 0, 0, 1, 98, 1), s)
        w = b.incoming[0]
        xy = project(w.origin, w.bearing, bullet_speed(2) * 20)
        b.hit(1, 2, xy, w.bearing, 20)
        self.assertEqual(b.model.stats["surf_samples"], 1)
        self.assertFalse(b.incoming)

    def test_bounds_all_bots(self):
        for name in ("Evolution", "Legacy", *NAMES, *HOLDOUTS):
            b = new_brain(name, 800, 600, seed=10)
            for tick in range(22):
                s = state(tick, count=4 if tick < 10 else 1, x=33, y=560)
                b.observe_self(s)
                for j in range(1, 4 if tick < 10 else 2):
                    b.scan(Scan(110 + j * 120, 110 + j * 100, tick * 4, 7, tick, 100, j), s)
                a = b.step(s, budget_ms=2)
                self.assertTrue(all(math.isfinite(v) for v in (a.turn, a.speed, a.gun, a.radar, a.fire)), name)
                self.assertLessEqual(abs(a.speed), 8)
                self.assertLessEqual(abs(a.turn), 10)
                self.assertLessEqual(abs(a.gun), 20)
                self.assertLessEqual(abs(a.radar), 45)
                self.assertTrue(a.fire == 0 or 0.1 <= a.fire <= 3)

    def test_stale_and_low_energy(self):
        b = EvolutionBrain(800, 600, seed=1)
        s = state()
        b.scan(Scan(500, 300, 0, 0, 0, 100, 1), s)
        self.assertEqual(b.step(state(51)).fire, 0)
        s = state(52)
        s.energy = 0.1
        self.assertEqual(b.step(s).fire, 0)

    def test_seed_sets_and_holdouts(self):
        a = set(seeds_for(5, "genetic", "duel", 0, 100))
        b = set(seeds_for(5, "validation", "duel", 0, 100))
        self.assertFalse(a & b)
        for mode in ("duel", "melee"):
            for _, names in settings_for(mode, 0, "genetic"):
                self.assertFalse(set(names) & set(HOLDOUTS))

    def test_sim_deterministic(self):
        styles = ["Evolution", "GhostBot"]
        a = battle(styles, 11, max_ticks=70)
        b = battle(styles, 11, max_ticks=70)
        for k in ("mean_ms", "max_ms"):
            a.pop(k)
            b.pop(k)
        self.assertEqual(a, b)
        self.assertTrue(0 <= a["share"] <= 1)

    def test_build_standalone(self):
        with tempfile.TemporaryDirectory() as d:
            paths = build_all(d)
            self.assertEqual(len(paths), 32)
            for p in paths:
                self.assertTrue((p / (p.name + ".json")).exists())
                self.assertTrue((p / "adapter.py").exists())
                self.assertTrue((p / (p.name + ".cmd")).exists())
                self.assertTrue((p / "bot_config.json").exists())


if __name__ == "__main__":
    unittest.main()
