from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from evolution import EvolutionBrain, Neighbors
from league import new_brain, new_model
from predator import *


class PredatorTests(unittest.TestCase):
    def test_fast_density(self):
        rng = random.Random(8)
        a = Neighbors()
        b = FastNeighbors()
        query = tuple(rng.random() for _ in range(8))
        for _ in range(80):
            f = tuple(rng.random() for _ in range(8))
            g = rng.uniform(-1.25, 1.25)
            a.add(1, f, g)
            b.add(1, f, g)
        x, _ = a.density(1, query)
        y, _ = b.density(1, query)
        self.assertLess(max(abs(q - r) for q, r in zip(x, y)), 0.025)

    def test_control_params(self):
        b = new_brain("TunedControl", 800, 600, seed=3)
        self.assertEqual(b.profiles, CHAMPION_PROFILES)
        self.assertIs(type(b), EvolutionBrain)

    def test_confirmed_shot_learning(self):
        b = new_brain("Predator", 800, 600, model=new_model("Predator"), seed=1)
        f = (0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0)
        c = (4, 1, 0, 0, "duel")
        b.pending_aim = (4, "duel", 0, 1, f, c)
        b.last_fire_model = "linear"
        b.confirmed_fire((100, 100), 1, 2, 0, 4)
        prev = Enemy(200, 100, 90, 0, 7, 100, 4)
        e = Enemy(200, 100, 90, 0, 9, 100, 4)
        b.resolve_virtual(e, prev)
        self.assertEqual(b.model.stats["reaction_samples"], 1)
        self.assertEqual(len(b.fired), 0)
        b.bullet_result(4, True)
        self.assertGreater(b.model.real_rewards[(c, "linear")][0], 1)
        self.assertEqual(len(b.active_bullets), 0)

    def test_hybrid_switch(self):
        conf = profile_config(CHAMPION_PROFILES)
        conf["styles"] = {"duel": "Assassin", "melee": "Hunter"}
        b = new_brain("Hybrid", 800, 600, model=new_model("Hybrid"), profiles=conf)
        b.observe_self(State(400, 300, 0, 0, 1, 100, 0, 0, 1, 3))
        self.assertIn("melee", b.flags)
        self.assertNotIn("react", b.flags)
        b.observe_self(State(400, 300, 0, 0, 2, 100, 0, 0, 1, 1))
        self.assertIn("react", b.flags)

    def test_all_actions(self):
        for name in list(FLAGS) + ["ChaosBot", "BerserkerBot", "EvolutionMirror", "TunedControl", "Hybrid"]:
            b = new_brain(name, 800, 600, model=new_model(name), seed=2)
            s = State(30, 40, 5, 6, 10, 100, 0, 0, 0, 3)
            b.observe_self(s)
            b.scan(Scan(240, 200, 45, 8, 10, 100, 1), s)
            a = b.step(s, budget_ms=10)
            self.assertLessEqual(abs(a.turn), 10)
            self.assertLessEqual(abs(a.speed), 8)
            self.assertLessEqual(abs(a.gun), 20)
            self.assertLessEqual(abs(a.radar), 45)
            self.assertTrue(0 <= a.fire <= 3)

    def test_possible_shadow_discount(self):
        b = new_brain("Phantom", 800, 600, model=new_model("Phantom"))
        w = Incoming((100, 300), 1, 2, 0, 1, 3, (3, 1, 0, 0, "duel"), 1.0, 0.0)
        base = EvolutionBrain.danger_curve(b, w)
        b._shadow_tick = 2
        b.active_bullets = [((400, 300), 1, 180, 2, 1)]
        curve = b.danger_curve(w)
        self.assertLess(curve[15], base[15])
        self.assertGreater(curve[15], 0)


if __name__ == "__main__":
    unittest.main()
