from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from brain import *


def state(t=0, xy=(400, 300), count=1, energy=100, gun=0, heat=0):
    return State(*xy, 0, 0, t, energy, gun, 0, heat, count)


class Tests(unittest.TestCase):
    def setUp(self):
        self.b = Brain(800, 600, seed=42)

    def test_angles(self):
        self.assertAlmostEqual(angle((0, 0), (0, 1)), 90)
        self.assertAlmostEqual(project((0, 0), 90, 10)[1], 10)
        self.assertEqual(norm(359), -1)

    def test_physics(self):
        self.assertEqual(bullet_speed(3), 11)
        self.assertEqual(damage(3), 16)
        self.assertAlmostEqual(damage(lethal(9)), 9)
        self.assertEqual(next_speed(8, -8), 6)
        self.assertEqual(next_speed(3, 8), 4)

    def test_inferred_wave(self):
        self.b.scan(Scan(100, 100, 0, 0, 0, 100, 1), state())
        self.b.scan(Scan(100, 100, 0, 0, 1, 98, 1), state(1))
        self.assertEqual(len(self.b.incoming), 1)
        self.assertEqual(self.b.incoming[0].power, 2)

    def test_damage_correction(self):
        self.b.scan(Scan(100, 100, 0, 0, 0, 100, 1), state())
        self.b.correction(1, 1, -2)
        self.b.scan(Scan(100, 100, 0, 0, 1, 98, 1), state(1))
        self.assertFalse(self.b.incoming)

    def test_simultaneous_hit_bonus(self):
        self.b.scan(Scan(100, 100, 0, 0, 0, 100, 1), state())
        self.b.correction(1, 1, 6)
        self.b.scan(Scan(100, 100, 0, 0, 1, 104, 1), state(1))
        self.assertEqual(self.b.incoming[0].power, 2)

    def test_heat_gate(self):
        self.b.scan(Scan(500, 300, 0, 0, 0, 100, 1), state())
        self.assertEqual(self.b.step(state(heat=1)).fire, 0)
        self.assertGreater(self.b.step(state()).fire, 0)
        self.assertEqual(self.b.step(state(energy=0.1)).fire, 0)

    def test_stale_target(self):
        self.b.scan(Scan(500, 300, 0, 0, 0, 100, 1), state())
        self.assertEqual(self.b.step(state(40)).fire, 0)

    def test_death_and_mode(self):
        self.b.scan(Scan(500, 300, 0, 0, 0, 100, 1), state(count=2))
        self.assertEqual(self.b.step(state(count=2)).mode, "MELEE")
        self.assertEqual(self.b.step(state(1)).mode, "DUEL")
        self.b.death(1)
        self.assertEqual(self.b.step(state(2)).mode, "SEARCH")

    def test_virtual_learning(self):
        for t in range(30):
            s = state(t)
            self.b.scan(Scan(500, 300, 0, 0, t, 100, 1), s)
            self.b.step(s)
        self.assertGreater(self.b.model.stats["virtual_resolved"], 0)
        self.assertTrue(self.b.model.gun_hist)

    def test_wall_smoothing(self):
        for p in [(20, 20), (780, 580), (20, 580), (780, 20)]:
            for a in range(0, 360, 45):
                wanted = self.b.wall_smooth(p, a, 1)
                self.assertGreaterEqual(self.b.wall(project(p, wanted, 115)), 29)

    def test_action_bounds(self):
        for t in range(80):
            s = state(t, xy=(20 + t % 5, 580 - t % 10), count=4 if t < 40 else 1)
            for i in range(3 if t < 40 else 1):
                self.b.scan(Scan(150 + i * 100, 120 + i * 100, 5 * t, 8, t, 100 - t // 16, i + 1), s)
            a = self.b.step(s)
            self.assertLessEqual(abs(a.turn), 10)
            self.assertLessEqual(abs(a.speed), 8)
            self.assertLessEqual(abs(a.gun), 20)
            self.assertLessEqual(abs(a.radar), 45)
            self.assertTrue(a.fire == 0 or 0.1 <= a.fire <= 3)

    def test_round_state_separation(self):
        self.b.model.stats["wins"] = 2
        self.b.dead.add(1)
        new = Brain(800, 600, model=self.b.model)
        self.assertEqual(new.model.stats["wins"], 2)
        self.assertFalse(new.dead)

    def test_wave_hit_learning(self):
        self.b.scan(Scan(100, 100, 0, 0, 0, 100, 1), state())
        self.b.scan(Scan(100, 100, 0, 0, 1, 98, 1), state(1))
        w = self.b.incoming[0]
        p = project(w.origin, w.bearing, bullet_speed(2) * 10)
        self.b.hit(1, 2, p, w.bearing, 10)
        self.assertEqual(self.b.model.stats["matched_waves"], 1)
        self.assertFalse(self.b.incoming)


if __name__ == "__main__":
    unittest.main()
