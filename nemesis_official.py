import argparse
import csv
import hashlib
import json
from pathlib import Path

from build_bots import ROOT, build_bot
from nemesis_lab import TRAIN, VARIANTS
from official import match, summary
from predator import CHAMPION_PROFILES
from train import atomic

SELECT = [(mode + "_" + name, opp) for mode, scenarios in TRAIN.items() for name, opp in scenarios]
VALID = [
    ("duel_Wraith", ["WraithBot"]),
    ("duel_Nemesis", ["NemesisBot"]),
    ("duel_Sentinel", ["SentinelBot"]),
    ("duel_Sniper", ["SniperBot"]),
    ("melee_A", ["WraithBot", "NemesisBot", "VortexBot"]),
    ("melee_B", ["SentinelBot", "PredatorMirror", "TitanBot", "GhostBot"]),
]
SMOKE = [
    ("duel_Ghost", ["GhostBot"]),
    ("melee_Mixed", ["ChaosBot", "TitanBot", "EvolutionMirror"]),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["smoke", "full"], default="smoke")
    p.add_argument("--candidates")
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()
    if min(a.rounds, a.repeats, a.width, a.height, a.timeout) < 1:
        p.error("Valores positivos necessarios")
    if a.phase == "full" and not a.candidates:
        p.error("Informe --candidates do treino offline")
    root = Path(a.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    variants = {"KageBot" + name: (name, CHAMPION_PROFILES) for name in VARIANTS}
    if a.candidates:
        data = json.loads(Path(a.candidates).read_text())
        styles = {m: data[m]["style"] for m in ("duel", "melee")}
        if any(s not in VARIANTS[2:] for s in styles.values()):
            raise ValueError("Estilo invalido em candidates.json")
        conf = {m: data[m]["profiles"][m] for m in ("duel", "melee")}
        conf["styles"] = styles
        variants["KageBotNemesisHybrid"] = ("NemesisHybrid", conf)
    labels = ["KageBotTunedControl", "KageBotPredator", "KageBotNemesisFull"] if a.phase == "smoke" else list(variants)
    if a.phase == "smoke" and "KageBotNemesisHybrid" in variants:
        labels.append("KageBotNemesisHybrid")
    manifest = json.loads(
        json.dumps(
            dict(
                phase=a.phase,
                rounds=a.rounds,
                repeats=a.repeats,
                width=a.width,
                height=a.height,
                variants=variants,
                code_hash=hashlib.sha256((ROOT / "engine/nemesis.py").read_bytes()).hexdigest(),
                runner_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                build_hash=hashlib.sha256((ROOT / "build_bots.py").read_bytes()).hexdigest(),
            )
        )
    )
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Checkpoint incompativel: escolha outra pasta")
    atomic(path, manifest)
    total = (
        len(labels) * len(SMOKE) if a.phase == "smoke" else len(labels) * len(SELECT) + 2 * len(VALID)
    ) * a.rounds * a.repeats
    print("ROUNDS OFICIAIS PLANEJADOS:", total, flush=True)
    rows = []
    done = 0

    def execute(phase, these, scenarios):
        nonlocal done
        r = []
        for label in these:
            style, profile = variants[label]
            for name, opp in scenarios:
                for rep in range(1, a.repeats + 1):
                    result = match(a, root, phase, label, style, profile, name, opp, rep)
                    r.append(result)
                    done += a.rounds
                    print(f"PROGRESS {done}/{total} | {phase} | {label} | {name}", flush=True)
        rows.extend(r)
        summ = summary(r)
        atomic(root / (phase + "_summary.json"), summ)
        return summ

    if a.phase == "smoke":
        execute("smoke", labels, SMOKE)
    else:
        scores = execute("selection", labels, SELECT)
        chosen = max((v for v in labels if v != "KageBotTunedControl"), key=lambda v: scores[v]["balanced_share"])
        atomic(root / "selected.json", dict(candidate=chosen, selection=scores))
        val = execute("validation", ["KageBotTunedControl", chosen], VALID)
        base = val["KageBotTunedControl"]
        winner = val[chosen]
        passed = (
            a.rounds >= 20
            and a.repeats >= 2
            and base["telemetry_complete"]
            and winner["telemetry_complete"]
            and winner["balanced_share"] > base["balanced_share"] + 0.01
            and all(winner["modes"][m]["share"] >= base["modes"][m]["share"] for m in ("duel", "melee"))
            and winner["skipped_rate"] <= max(0.005, base["skipped_rate"] + 0.002)
        )
        style, profile = variants[chosen]
        atomic(
            root / "decision.json",
            dict(
                candidate=chosen,
                control=base,
                nemesis=winner,
                style=style,
                profiles=profile,
                passes_gate=bool(passed),
            ),
        )
        build_bot(root / "candidate", "KageBotNemesisCandidate", style, profile)

    if rows:
        with (root / "official_results.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("BENCHMARK FINALIZADO:", root, flush=True)


if __name__ == "__main__":
    main()
