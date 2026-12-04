import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics

from simulator import series
from evolution import DEFAULT_PROFILES, LIMITS, profile_config
from league import HOLDOUTS, NAMES

ROOT = Path(__file__).resolve().parent

PRESETS = {
    "smoke": dict(generations=1, population=2, rounds=1, tpe=0, validation=2),
    "standard": dict(generations=3, population=6, rounds=3, tpe=4, validation=6),
    "intensive": dict(generations=5, population=12, rounds=6, tpe=15, validation=20),
    "marathon": dict(generations=10, population=30, rounds=20, tpe=100, validation=100),
}

KEYS = {
    "duel": tuple(k for k in LIMITS if k not in ("melee_power", "melee_repulsion", "center_weight", "radar_lock")),
    "melee": tuple(k for k in LIMITS if k not in ("risk_distance", "wave_horizon")),
}


def atomic(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, p)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint():
    files = sorted((ROOT / "engine").glob("*.py")) + [ROOT / "simulator.py", ROOT / "train.py"]
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()


def rng_for(*bits):
    return random.Random(int(digest(bits)[:16], 16))


def seeds_for(base, stage, mode, gen, n):
    rng = rng_for(base, stage, mode, gen)
    return [rng.randrange(2**48) for _ in range(n)]


def settings_for(mode, gen, stage):
    if stage == "validation":
        if mode == "duel":
            return [("duel_" + n, [n]) for n in HOLDOUTS]
        return [
            ("heldout_trio", list(HOLDOUTS)),
            ("heldout_mix", ["VortexBot", "WraithBot", "KageBotMirror", "SentinelBot"]),
        ]
    if mode == "duel":
        peers = list(NAMES[:6])
        i = (3 * gen) % 6
        mirror = "Champion" if gen > 0 or stage == "refine" else "KageBotMirror"
        return [("duel_" + n, [n]) for n in peers[i : i + 3]] + [("self_play", [mirror])]
    layouts = [["GhostBot", "SniperBot", "TitanBot"], ["PredatorBot", "PhantomBot", "OracleBot"]]
    mirror = "Champion" if gen > 0 or stage == "refine" else "KageBotMirror"
    return [
        ("melee_A", layouts[gen % 2] + [mirror]),
        ("melee_B", layouts[(gen + 1) % 2] + ["KageBotMirror"]),
    ]


def task_run(task):
    return series(
        task["styles"],
        task["seeds"],
        task["profiles"],
        task["champion"],
        task["width"],
        task["height"],
        task["max_ticks"],
        task.get("budget_ms"),
    )


def utility(rows):
    return statistics.mean(
        r["share"]
        + 0.12 * r["win"]
        + 0.04 * r["survived"]
        - 0.012 * min(10, r["walls"])
        - 0.035 * (1 - r["resolved"])
        for r in rows
    )


def metrics(rows):
    return dict(
        rounds=len(rows),
        objective=utility(rows),
        share=statistics.mean(r["share"] for r in rows),
        win_rate=statistics.mean(r["win"] for r in rows),
        survival=statistics.mean(r["survived"] for r in rows),
        resolution=statistics.mean(r["resolved"] for r in rows),
        accuracy=sum(r["hits"] for r in rows) / max(1, sum(r["shots"] for r in rows)),
        damage=statistics.mean(r["damage"] for r in rows),
        received=statistics.mean(r["received"] for r in rows),
        walls=sum(r["walls"] for r in rows),
        mean_ms=statistics.mean(r["mean_ms"] for r in rows),
    )


def random_genome(mode, rng):
    base = DEFAULT_PROFILES[mode].copy()
    for k in KEYS[mode]:
        lo, hi = LIMITS[k]
        base[k] = rng.uniform(lo, hi)
    return base


def mutate(mode, a, b, rng, scale):
    out = a.copy()
    for k in KEYS[mode]:
        lo, hi = LIMITS[k]
        v = a[k] if rng.random() < 0.55 else b[k]
        if rng.random() < 0.45:
            v += rng.gauss(0, (hi - lo) * scale)
        out[k] = min(hi, max(lo, v))
    return out


class Lab:
    def __init__(self, args):
        self.a = args
        self.out = Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.p = PRESETS[args.preset].copy()
        if args.rounds_override is not None:
            self.p["rounds"] = args.rounds_override
            self.p["validation"] = args.rounds_override
        if args.no_tpe:
            self.p["tpe"] = 0
        try:
            import optuna

            self.optuna = optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            self.optuna = None
        refinement = "optuna_tpe" if self.optuna and self.p["tpe"] else ("seeded_mutation" if self.p["tpe"] else "none")
        self.manifest = dict(
            version="2.0.0",
            fingerprint=fingerprint(),
            preset=args.preset,
            settings=self.p,
            seed=args.seed,
            width=args.width,
            height=args.height,
            max_ticks=args.max_ticks,
            budget_ms=args.budget_ms,
            refinement=refinement,
        )
        path = self.out / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != self.manifest:
            raise RuntimeError("Checkpoint incompativel: escolha outra pasta ou mantenha o mesmo codigo e configuracao.")
        atomic(path, self.manifest)
        p = self.p
        self.total = (p["generations"] * p["population"] + p["tpe"]) * 6 * p["rounds"] + 15 * p["validation"]
        self.completed = 0
        self.results = []
        print("Rounds planejados:", self.total, "workers:", args.workers, "refinamento:", self.manifest["refinement"], flush=True)

    def evaluate(self, pool, stage, mode, gen, candidates, champion):
        tasks = []
        out = {cid: [] for cid, _, _ in candidates}
        n = self.p["validation"] if stage == "validation" else self.p["rounds"]
        for cid, style, profiles in candidates:
            for scenario, opponents in settings_for(mode, gen, stage):
                ss = seeds_for(self.a.seed, stage, mode, gen, n)
                task = dict(
                    styles=[style, *opponents],
                    seeds=ss,
                    profiles=profiles,
                    champion=champion,
                    width=self.a.width,
                    height=self.a.height,
                    max_ticks=self.a.max_ticks,
                    budget_ms=self.a.budget_ms,
                )
                file = self.out / "checkpoints" / stage / mode / f"{gen}_{cid}_{scenario}.json"
                tasks.append((cid, scenario, task, file))
        pending = {}

        def ingest(cid, scenario, rows, reused=False):
            self.completed += len(rows)
            out[cid].extend(rows)
            self.results.extend(
                dict(stage=stage, mode=mode, generation=gen, candidate=cid, scenario=scenario, **r) for r in rows
            )
            tag = " [checkpoint]" if reused else ""
            print(
                f"{self.completed}/{self.total} | {stage}/{mode} g{gen} {cid} {scenario} | share {metrics(rows)['share']:.3f}{tag}",
                flush=True,
            )

        for cid, scenario, task, file in tasks:
            if file.exists():
                data = json.loads(file.read_text())
                rows = data["rows"]
                if data["key"] != digest(task) or len(rows) != len(task["seeds"]):
                    raise RuntimeError("Checkpoint invalido: " + str(file))
                ingest(cid, scenario, rows, True)
            else:
                pending[pool.submit(task_run, task)] = (cid, scenario, task, file)
        for future in cf.as_completed(pending):
            cid, scenario, task, file = pending[future]
            rows = future.result()
            atomic(file, dict(key=digest(task), rows=rows))
            ingest(cid, scenario, rows)
        return {cid: metrics(rows) for cid, rows in out.items()}

    def genetic(self, pool, mode, profiles):
        rng = rng_for(self.a.seed, "population", mode)
        pop = self.p["population"]
        prev = []
        champion = profile_config(profiles)
        for gen in range(self.p["generations"]):
            base = profiles[mode].copy()
            genes = [base]
            if gen == 0:
                genes.extend(random_genome(mode, rng) for _ in range(pop - 1))
            else:
                genes = [champion[mode].copy(), base]
                while len(genes) < pop:
                    if rng.random() < 0.16:
                        genes.append(random_genome(mode, rng))
                    else:
                        a = rng.choice(prev)
                        b = rng.choice(prev)
                        scale = max(0.045, 0.20 * (1 - gen / self.p["generations"]))
                        genes.append(mutate(mode, a, b, rng, scale))
            candidates = []
            for i, g in enumerate(genes):
                cfg = profile_config(profiles)
                cfg[mode] = g
                candidates.append((f"c{i:03}", "Evolution", cfg))
            m = self.evaluate(pool, "genetic", mode, gen, candidates, champion)
            ordered = sorted(range(len(genes)), key=lambda i: (-m[f"c{i:03}"]["objective"], i))
            prev = [genes[i] for i in ordered[: max(2, pop // 3)]]
            champion = profile_config(profiles)
            champion[mode] = genes[ordered[0]]
            atomic(
                self.out / "selection" / f"{mode}_gen{gen}.json",
                dict(metrics=m, winner=f"c{ordered[0]:03}", champion=champion, genes=genes),
            )
        return champion

    def refine(self, pool, mode, profiles, champion):
        nt = self.p["tpe"]
        frozen = profile_config(champion)
        if nt == 0:
            return champion
        scores = []
        for i in range(nt):
            plan = self.out / "selection" / f"{mode}_tpe{i}.json"
            if plan.exists():
                g = json.loads(plan.read_text())["gene"]
            else:
                if i == 0:
                    g = champion[mode].copy()
                elif i == 1:
                    g = DEFAULT_PROFILES[mode].copy()
                elif self.optuna:
                    opt = self.optuna
                    study = opt.create_study(
                        direction="maximize",
                        sampler=opt.samplers.TPESampler(
                            seed=rng_for(self.a.seed, mode, i).randrange(2**32),
                            n_startup_trials=min(8, max(2, nt // 3)),
                        ),
                    )
                    distributions = {k: opt.distributions.FloatDistribution(*LIMITS[k]) for k in KEYS[mode]}
                    for gene, val in scores:
                        study.add_trial(
                            opt.trial.create_trial(
                                params={k: gene[k] for k in KEYS[mode]},
                                distributions=distributions,
                                value=val,
                            )
                        )
                    trial = study.ask()
                    g = champion[mode].copy()
                    g.update({k: trial.suggest_float(k, *LIMITS[k]) for k in KEYS[mode]})
                else:
                    elite = sorted(scores, key=lambda x: -x[1])[: max(1, len(scores) // 3)]
                    g = mutate(
                        mode,
                        elite[0][0],
                        rng_for(self.a.seed, mode, i, "parent").choice(elite)[0],
                        rng_for(self.a.seed, mode, i, "mutation"),
                        0.12,
                    )
                atomic(plan, dict(gene=g))
            cfg = profile_config(profiles)
            cfg[mode] = g
            cid = f"t{i:03}"
            metrics_ = self.evaluate(pool, "refine", mode, self.p["generations"], [(cid, "Evolution", cfg)], frozen)
            scores.append((g, metrics_[cid]["objective"]))
            atomic(plan, dict(gene=g, metrics=metrics_[cid]))
        champion = profile_config(profiles)
        champion[mode] = max(scores, key=lambda x: x[1])[0]
        return champion

    def run(self):
        profiles = profile_config()
        with cf.ProcessPoolExecutor(max_workers=self.a.workers) as pool:
            for mode in ("duel", "melee"):
                g = self.genetic(pool, mode, profiles)
                g = self.refine(pool, mode, profiles, g)
                profiles[mode] = g[mode]
                atomic(self.out / "tuned_profiles.json", profiles)
            validation = {}
            for mode in ("duel", "melee"):
                validation[mode] = self.evaluate(
                    pool,
                    "validation",
                    mode,
                    0,
                    [("legacy", "Legacy", None), ("default", "Evolution", profile_config()), ("tuned", "Evolution", profiles)],
                    None,
                )
        result = dict(
            planned_rounds=self.total,
            completed_rounds=self.completed,
            validation=validation,
            tuned_profiles=profiles,
        )
        atomic(self.out / "summary.json", result)
        fields = list(self.results[0])
        tmp = self.out / "rounds.csv.tmp"
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.results)
        os.replace(tmp, self.out / "rounds.csv")
        print(json.dumps(result, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="standard")
    p.add_argument("--seed", type=int, default=40771)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    p.add_argument("--out", default="runs/standard")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--max-ticks", type=int, default=1600)
    p.add_argument("--budget-ms", type=float, default=None)
    p.add_argument("--rounds-override", type=int)
    p.add_argument("--no-tpe", action="store_true")
    a = p.parse_args()
    if min(a.workers, a.width, a.height, a.max_ticks) < 1 or (a.rounds_override is not None and a.rounds_override < 1):
        p.error("Invalid numeric settings")
    Lab(a).run()


if __name__ == "__main__":
    main()
