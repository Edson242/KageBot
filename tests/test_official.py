from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from official import read_results, summary


class OfficialTests(unittest.TestCase):
    def test_csv_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "score.csv"
            p.write_text(
                "battle,rounds,width,height,rank,bot,version,total,survival,bullet_damage,ram_damage,first_places\n"
                "1,3,800,600,1,A,1,300,150,150,0,3\n"
                "1,3,800,600,2,B,1,50,0,50,0,0\n"
            )
            _, total = read_results(p, ["A", "B"], 3, 800, 600)
            self.assertEqual(total, 350)
            with self.assertRaises(ValueError):
                read_results(p, ["A", "B"], 4, 800, 600)

    def test_balanced_objective(self):
        rows = [
            dict(
                variant="A",
                mode="duel",
                scenario="d" + str(i),
                share=0.8,
                wins=3,
                rounds=3,
                telemetry_rounds=3,
                turns=300,
                skipped=1,
            )
            for i in range(3)
        ]
        rows.append(
            dict(
                variant="A",
                mode="melee",
                scenario="m",
                share=0.2,
                wins=1,
                rounds=3,
                telemetry_rounds=3,
                turns=300,
                skipped=1,
            )
        )
        s = summary(rows)["A"]
        self.assertAlmostEqual(s["balanced_share"], 0.5)
        self.assertTrue(s["telemetry_complete"])


if __name__ == "__main__":
    unittest.main()
