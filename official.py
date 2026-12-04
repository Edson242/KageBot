import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys

from build_bots import ROOT, build_bot
from evolution import profile_config
from train import atomic, digest, fingerprint

SELECTION = [
    ("duel_Ghost", ["GhostBot"]),
    ("duel_Phantom", ["PhantomBot"]),
    ("duel_Oracle", ["OracleBot"]),
    ("duel_Mirror", ["KageBotMirror"]),
    ("melee_A", ["SniperBot", "TitanBot", "GhostBot", "KageBotMirror"]),
    ("melee_B", ["PredatorBot", "PhantomBot", "OracleBot", "KageBotMirror"]),
]

VALIDATION = [
    ("duel_Vortex", ["VortexBot"]),
    ("duel_Sentinel", ["SentinelBot"]),
    ("duel_Wraith", ["WraithBot"]),
    ("melee_holdout_A", ["VortexBot", "SentinelBot", "WraithBot"]),
    ("melee_holdout_B", ["VortexBot", "SentinelBot", "WraithBot", "KageBotMirror"]),
]

SMOKE = [
    ("duel_Ghost", ["GhostBot"]),
    ("melee_A", ["GhostBot", "TitanBot", "KageBotMirror"]),
]

TELEMETRY_KEYS = (
    "shots",
    "hits",
    "skipped",
    "wall_hits",
    "turns",
    "bot_collisions",
    "knn_samples",
    "surf_samples",
    "received_damage_milli",
    "reaction_samples",
    "shadow_predictions",
    "beam_decisions",
    "nemesis_shots_resolved",
    "nemesis_beam_decisions",
    "nemesis_budget_fallback",
    "perf_gun_cache_hits",
    "perf_movement_cache_hits",
    "perf_power_decisions",
    "perf_budget_fallback",
    "perf_movement_fallback",
    "perf_gun_budget_skip",
    "perf_duplicate_observe_avoided",
    "perf_movement_evaluations",
)


def read_results(path, expected, rounds, width, height):
    with Path(path).open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {r["bot"] for r in rows} != set(expected):
        raise ValueError("Missing/unexpected bots in " + str(path))
    if any(
        int(r["battle"]) != 1
        or int(r["rounds"]) != rounds
        or int(r["width"]) != width
        or int(r["height"]) != height
        for r in rows
    ):
        raise ValueError("Incomplete or mismatched official round count")
    if sum(int(r["first_places"]) for r in rows) > rounds:
        raise ValueError("Inconsistent win count")
    total = sum(int(r["total"]) for r in rows)
    if total <= 0:
        raise ValueError("No valid score")
    return rows, total


def telemetry(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary(rows):
    out = {}
    for label in sorted({r["variant"] for r in rows}):
        by = {}
        for mode in ("duel", "melee"):
            subset = [r for r in rows if r["variant"] == label and r["mode"] == mode]
            if not subset:
                continue
            scenarios = {}
            for s in sorted({r["scenario"] for r in subset}):
                items = [r for r in subset if r["scenario"] == s]
                scenarios[s] = statistics.mean(r["share"] for r in items)
            by[mode] = dict(
                share=statistics.mean(scenarios.values()),
                scenarios=scenarios,
                win_rate=sum(r["wins"] for r in subset) / sum(r["rounds"] for r in subset),
                rounds=sum(r["rounds"] for r in subset),
            )
        subset = [r for r in rows if r["variant"] == label]
        complete = all(r["telemetry_rounds"] == r["rounds"] and r["turns"] is not None for r in subset)
        turns = sum(r["turns"] or 0 for r in subset)
        skipped = sum(r["skipped"] or 0 for r in subset)
        out[label] = dict(
            modes=by,
            balanced_share=statistics.mean(v["share"] for v in by.values()),
            telemetry_complete=complete,
            skipped_rate=skipped / max(1, turns + skipped) if complete else None,
        )
    return out


def match(a, root, phase, label, style, profiles, scenario, opponents, rep):
    dest = root / phase / f"{label}_{scenario}_rep{rep:02}"
    dest.mkdir(parents=True, exist_ok=True)
    expected = [label, *opponents]
    sig = digest(dict(style=style, profiles=profiles, opponents=opponents, rep=rep))
    complete = dest / "complete.json"
    score = dest / "scores.csv"
    filename = "telemetry.jsonl"
    if complete.exists():
        data = json.loads(complete.read_text())
        read_results(score, expected, a.rounds, a.width, a.height)
        if data["signature"] != sig:
            raise RuntimeError("Conflicting official checkpoint")
        print("checkpoint", phase, label, scenario, rep, flush=True)
        return data["row"]

    work = dest / "bots"
    shutil.rmtree(work, ignore_errors=True)
    bot = build_bot(work, label, style, profiles, True, sys.executable)
    dirs = [build_bot(work, n, n, None, True, sys.executable) for n in opponents]
    temp = dest / "partial.csv"
    temp.unlink(missing_ok=True)
    exec_args = shlex.join(map(str, [a.rounds, 1, a.width, a.height, temp, bot, *dirs]))
    cmd = ["mvn", "-B", "-q", "exec:java", "-Dexec.args=" + exec_args]
    print("running", phase, label, scenario, rep, flush=True)
    with (dest / "runner.log").open("w", encoding="utf8") as log:
        res = subprocess.run(
            cmd,
            cwd=ROOT / "official-runner",
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=a.timeout,
            check=False,
        )
    if res.returncode:
        raise RuntimeError(f"Maven exit={res.returncode}; inspect {dest}/runner.log")
    rows, total = read_results(temp, expected, a.rounds, a.width, a.height)
    os.replace(temp, score)
    own = next(r for r in rows if r["bot"] == label)
    tdata = telemetry(bot / filename)
    for d in [bot, *dirs]:
        if (d / filename).exists():
            shutil.copy2(d / filename, dest / f"{d.name}_telemetry.jsonl")
    row = dict(
        phase=phase,
        variant=label,
        scenario=scenario,
        mode="duel" if len(opponents) == 1 else "melee",
        repeat=rep,
        rounds=a.rounds,
        rank=int(own["rank"]),
        total=int(own["total"]),
        share=int(own["total"]) / total,
        wins=int(own["first_places"]),
        damage=int(own["bullet_damage"]),
        telemetry_rounds=len(tdata),
    )
    for key in TELEMETRY_KEYS:
        row[key] = sum(r.get(key, 0) for r in tdata) if tdata else None
    row["accuracy"] = row["hits"] / max(1, row["shots"]) if tdata else None
    row["max_decision_ms"] = max((r.get("max_decision_ms", 0) for r in tdata), default=None)
    atomic(complete, dict(signature=sig, row=row))
    shutil.rmtree(work, ignore_errors=True)
    print("done", phase, label, scenario, rep, "share", round(row["share"], 4), "telemetry", len(tdata), "/", a.rounds, flush=True)
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["smoke", "full"], default="smoke")
    p.add_argument("--profiles")
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()
    if min(a.rounds, a.repeats, a.width, a.height, a.timeout) < 1:
        p.error("Positive configuration required")
    root = Path(a.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tuned = profile_config(json.loads(Path(a.profiles).read_text()) if a.profiles else None)
    default = profile_config()
    variants = {
        "KageBotLegacy": ("Legacy", None),
        "KageBotEvolutionDefault": ("Evolution", default),
        "KageBotEvolutionTuned": ("Evolution", tuned),
        "KageBotEvolutionDuel": ("Evolution", dict(duel=tuned["duel"], melee=default["melee"])),
        "KageBotEvolutionMelee": ("Evolution", dict(duel=default["duel"], melee=tuned["melee"])),
    }
    manifest = dict(
        fingerprint=fingerprint(),
        runner_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        phase=a.phase,
        rounds=a.rounds,
        repeats=a.repeats,
        width=a.width,
        height=a.height,
        variants=variants,
    )
    manifest = json.loads(json.dumps(manifest))
    mp = root / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise RuntimeError("Official checkpoints incompatible, choose new output path")
    atomic(mp, manifest)
    allrows = []

    def run(phase, labels, scenarios):
        rows = []
        for label in labels:
            style, profiles = variants[label]
            for scenario, opponents in scenarios:
                for rep in range(1, a.repeats + 1):
                    rows.append(match(a, root, phase, label, style, profiles, scenario, opponents, rep))
        allrows.extend(rows)
        atomic(root / f"{phase}_summary.json", summary(rows))
        return rows

    if a.phase == "smoke":
        run("smoke", ["KageBotLegacy", "KageBotEvolutionDefault"], SMOKE)
    else:
        selection = summary(run("selection", list(variants), SELECTION))
        candidate = max((x for x in variants if x != "KageBotLegacy"), key=lambda x: selection[x]["balanced_share"])
        atomic(root / "selected.json", dict(candidate=candidate, selection=selection))
        validation = summary(run("validation", ["KageBotLegacy", candidate], VALIDATION))
        base = validation["KageBotLegacy"]
        cand = validation[candidate]
        passes = (
            cand["balanced_share"] > base["balanced_share"] + 0.01
            and all(cand["modes"][m]["share"] >= base["modes"][m]["share"] - 0.01 for m in ("duel", "melee"))
            and a.rounds >= 20
            and a.repeats >= 2
            and base["telemetry_complete"]
            and cand["telemetry_complete"]
            and cand["skipped_rate"] <= max(0.005, base["skipped_rate"] + 0.002)
        )
        atomic(
            root / "decision.json",
            dict(
                candidate=candidate,
                legacy=base,
                evolution=cand,
                passes_gate=passes,
                selected_profiles=variants[candidate][1],
            ),
        )

    with (root / "official_results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
        writer.writeheader()
        writer.writerows(allrows)
    print("Official test complete:", root, flush=True)


if __name__ == "__main__":
    main()
