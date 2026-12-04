import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
from pathlib import Path
import random
import time

from simulator import series
from train import atomic, digest, metrics
from evolution import LIMITS, profile_config
from predator import CHAMPION_PROFILES

VARIANTS = ["NemesisAim", "PerfCache", "PerfFire", "PerfBudget", "PerfBalanced"]
CANDIDATES = VARIANTS[1:]

TRAIN = {
    "duel": [
        ("phantom", ["PhantomBot"]),
        ("reaper", ["ReaperBot"]),
        ("chaos", ["ChaosBot"]),
        ("mirror", ["EvolutionMirror"]),
    ],
    "melee": [
        ("mixed", ["HydraBot", "BerserkerBot", "ShadowBot"]),
        ("mirror_melee", ["EvolutionMirror", "OracleBot", "ReaperBot"]),
    ],
}

HOLD = {
    "duel": [
        ("wraith", ["WraithBot"]),
        ("nemesis", ["NemesisBot"]),
        ("vortex", ["VortexBot"]),
        ("sentinel", ["SentinelBot"]),
    ],
    "melee": [
        ("hold_a", ["WraithBot", "NemesisBot", "VortexBot"]),
        ("hold_b", ["SentinelBot", "PredatorMirror", "TitanBot", "GhostBot"]),
    ],
}

PRESETS = {
    "smoke": (1, 0, 1, 2),
    "standard": (3, 8, 3, 5),
    "intensive": (8, 24, 5, 15),
    "marathon": (20, 80, 10, 40),
    "ultra": (30, 240, 20, 100),
}

KEYS = {
    "duel": [
        "power_scale",
        "orbit_distance",
        "wall_weight",
        "wave_weight",
        "gun_explore",
        "knn_weight",
        "aggression",
        "risk_distance",
        "mobility",
        "reversal",
    ],
    "melee": [
        "power_scale",
        "melee_power",
        "orbit_distance",
        "wall_weight",
        "wave_weight",
        "melee_repulsion",
        "center_weight",
        "gun_explore",
        "knn_weight",
        "aggression",
        "mobility",
        "radar_lock",
    ],
}


def seed_list(seed, stage, mode, n):
    r = random.Random(int(digest([seed, stage, mode])[:16], 16))
    return [r.randrange(2**48) for _ in range(n)]


def task(t):
    return series(t["styles"], t["seeds"], t["profiles"], None, t["width"], t["height"], t["max_ticks"], t["budget_ms"])


def planned_rounds(preset):
    ns, trials, nt, nv = PRESETS[preset]
    return (len(VARIANTS) * ns + trials * nt + 2 * nv) * 6


def run(a):
    output = Path(a.out)
    output.mkdir(parents=True, exist_ok=True)
    ns, trials, nt, nv = PRESETS[a.preset]
    total = planned_rounds(a.preset)
    done = 0
    record = []
    start = time.monotonic()
    root = Path(__file__).resolve().parent
    engine_files = (
        "brain.py",
        "evolution.py",
        "predator.py",
        "nemesis.py",
        "performance.py",
        "league.py",
        "league_predecessor.py",
    )
    code_hash = hashlib.sha256(b"".join((root / "engine" / x).read_bytes() for x in engine_files)).hexdigest()
    manifest = dict(
        preset=a.preset,
        seed=a.seed,
        width=a.width,
        height=a.height,
        max_ticks=a.max_ticks,
        budget_ms=a.budget_ms,
        code_hash=code_hash,
        lab_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        simulator_hash=hashlib.sha256((root / "simulator.py").read_bytes()).hexdigest(),
        version=3.2,
    )
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Checkpoint incompativel. Use uma nova pasta ou mantenha o mesmo codigo e parametros.")
    atomic(path, manifest)
    print(f"ROUNDS PLANEJADOS: {total}", flush=True)

    def evaluate(pool, stage, mode, label, style, profiles, n, scenarios):
        nonlocal done
        pending = {}
        allrows = []

        def collect(scenario, t, file, rows, cached):
            nonlocal done
            if not cached:
                atomic(file, dict(key=digest(t), rows=rows))
            done += len(rows)
            allrows.extend(rows)
            record.extend(dict(stage=stage, mode=mode, label=label, style=style, scenario=scenario, **row) for row in rows)
            tag = " [checkpoint]" if cached else ""
            print(f"{done}/{total} | {stage} | {mode} | {label} | {scenario} | share={metrics(rows)['share']:.4f}{tag}", flush=True)

        for name, opp in scenarios:
            t = dict(
                styles=[style, *opp],
                seeds=seed_list(a.seed, stage, mode, n),
                profiles=profiles,
                width=a.width,
                height=a.height,
                max_ticks=a.max_ticks,
                budget_ms=a.budget_ms,
            )
            file = output / "checkpoints" / stage / mode / f"{label}_{name}.json"
            if file.exists():
                saved = json.loads(file.read_text())
                if saved["key"] != digest(t) or len(saved["rows"]) != n:
                    raise RuntimeError("Checkpoint invalido: " + str(file))
                collect(name, t, file, saved["rows"], True)
            else:
                pending[pool.submit(task, t)] = (name, t, file)
        for future in cf.as_completed(pending):
            name, t, file = pending[future]
            collect(name, t, file, future.result(), False)
        return metrics(allrows)

    selection = {}
    validation = {}
    chosen = {}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for mode in ("duel", "melee"):
            selection[mode] = {
                v: evaluate(pool, "ablation", mode, v, v, CHAMPION_PROFILES, ns, TRAIN[mode]) for v in VARIANTS
            }
            best = max(CANDIDATES, key=lambda v: selection[mode][v]["objective"])
            params = profile_config(CHAMPION_PROFILES)
            if trials:
                import optuna

                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(
                    directions=["maximize", "maximize"],
                    sampler=optuna.samplers.NSGAIISampler(seed=a.seed + (mode == "melee"), population_size=8),
                )
                study.enqueue_trial({k: params[mode][k] for k in KEYS[mode]})
                trials_data = []
                for i in range(trials):
                    trial = study.ask()
                    p = profile_config(CHAMPION_PROFILES)
                    for k in KEYS[mode]:
                        lo, hi = LIMITS[k]
                        base = params[mode][k]
                        span = 0.20 * (hi - lo)
                        p[mode][k] = trial.suggest_float(k, max(lo, base - span), min(hi, base + span))
                    result = evaluate(pool, "tune", mode, f"trial_{i:03}", best, p, nt, TRAIN[mode])
                    study.tell(trial, [result["share"], result["win_rate"]])
                    trials_data.append((p, result))
                front = {t.number for t in study.best_trials}
                index = max(front, key=lambda i: trials_data[i][1]["objective"])
                params = trials_data[index][0]
            chosen[mode] = dict(style=best, profiles=params)
            validation[mode] = {
                "control": evaluate(pool, "holdout", mode, "control", "NemesisAim", CHAMPION_PROFILES, nv, HOLD[mode]),
                "candidate": evaluate(pool, "holdout", mode, "candidate", best, params, nv, HOLD[mode]),
            }
            atomic(output / "partial_summary.json", dict(selection=selection, chosen=chosen, validation=validation))

    summary_data = dict(
        planned_rounds=total,
        completed_rounds=done,
        selection=selection,
        chosen=chosen,
        validation=validation,
        elapsed_seconds=round(time.monotonic() - start, 2),
    )
    atomic(output / "summary.json", summary_data)
    atomic(output / "candidates.json", chosen)
    if record:
        with (output / "rounds.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(record[0]))
            writer.writeheader()
            writer.writerows(record)
    print("CONCLUIDO:", output, flush=True)
    return summary_data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="smoke")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=40771)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--max-ticks", type=int, default=1600)
    p.add_argument("--budget-ms", type=float, default=None)
    a = p.parse_args()
    if min(a.workers, a.width, a.height, a.max_ticks) < 1:
        p.error("Valores invalidos")
    run(a)
