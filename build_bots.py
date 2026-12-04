import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))

from evolution import profile_config
from league import CHAMPION_PROFILES, FLAGS, HOLDOUTS, NAMES
from nemesis import NEMESIS_FLAGS
from performance import PERF_STYLES

ENGINE_FILES = (
    "brain.py",
    "evolution.py",
    "league.py",
    "league_predecessor.py",
    "adapter.py",
    "predator.py",
    "nemesis.py",
    "performance.py",
)


def _bot_version(style):
    if style in ("Legacy", "KageBotMirror"):
        return "1.0.0"
    if style in PERF_STYLES or style == "PerfHybrid":
        return "3.2.0"
    if style in NEMESIS_FLAGS or style == "NemesisHybrid":
        return "3.1.0"
    if style in FLAGS or style == "Hybrid":
        return "3.0.0"
    return "2.0.0"


def _bot_profiles(style, profiles):
    if style in ("Hybrid", "NemesisHybrid", "PerfHybrid"):
        return profiles
    if style in FLAGS or style in NEMESIS_FLAGS or style in PERF_STYLES:
        return profile_config(profiles or CHAMPION_PROFILES)
    if style in ("Evolution", "Champion"):
        return profile_config(profiles)
    return None


def build_bot(dest, name, style, profiles=None, telemetry=False, python=None):
    dest = Path(dest) / name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ENGINE_FILES:
        shutil.copy2(ROOT / "engine" / filename, dest / filename)

    entry = 'from adapter import CompetitionBot\n\nif __name__ == "__main__":\n    CompetitionBot(__file__).start()\n'
    (dest / f"{name}.py").write_text(entry, encoding="utf8")

    metadata = {
        "name": name,
        "version": _bot_version(style),
        "authors": ["Equipe KageBot"],
        "description": f"KageBot: {style}",
        "countryCodes": ["BR"],
        "gameTypes": ["classic", "1v1", "melee"],
        "platform": "Python 3.10+",
        "programmingLang": "Python",
    }
    (dest / f"{name}.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")

    bot_cfg = {
        "style": style,
        "profiles": _bot_profiles(style, profiles),
        "telemetry": telemetry,
    }
    (dest / "bot_config.json").write_text(json.dumps(bot_cfg, indent=2), encoding="utf8")
    shutil.copy2(ROOT / "requirements.txt", dest / "requirements.txt")

    py = f'"{python}"' if python else "python3"
    sh_path = dest / f"{name}.sh"
    sh_path.write_text(
        f'#!/bin/sh\ncd "$(dirname "$0")" || exit 1\n'
        f"if [ -x .venv/bin/python ]; then exec .venv/bin/python {name}.py; else exec {py} {name}.py; fi\n",
        encoding="utf8",
    )
    sh_path.chmod(0o755)

    cmd_content = (
        '@echo off\ncd /d "%~dp0"\n'
        f'if exist ".venv\\Scripts\\python.exe" (\n  ".venv\\Scripts\\python.exe" {name}.py\n'
        f") else (\n  python {name}.py\n)\n"
    )
    (dest / f"{name}.cmd").write_text(cmd_content, encoding="utf8")
    return dest


def build_all(dest, profiles=None, telemetry=False, python=None):
    core = [
        build_bot(dest, "KageBotEvolution", "Evolution", profiles, telemetry, python),
        build_bot(dest, "KageBotLegacy", "Legacy", None, telemetry, python),
        build_bot(dest, "KageBotNemesisHybrid", "NemesisHybrid", None, telemetry, python),
    ]
    variants = (
        "TunedControl",
        "Predator",
        "NemesisFast",
        "NemesisAim",
        "NemesisDefense",
        "NemesisMelee",
        "NemesisFull",
        *PERF_STYLES,
    )
    extra_opponents = (
        "ReaperBot",
        "NemesisBot",
        "ShadowBot",
        "ChaosBot",
        "BerserkerBot",
        "HydraBot",
        "EvolutionMirror",
        "PredatorMirror",
    )
    return (
        core
        + [build_bot(dest, "KageBot" + v, v, None, telemetry, python) for v in variants]
        + [build_bot(dest, n, n, None, telemetry, python) for n in NAMES + HOLDOUTS + extra_opponents]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="bots")
    parser.add_argument("--profiles")
    parser.add_argument("--telemetry", action="store_true")
    args = parser.parse_args()
    loaded = json.loads(Path(args.profiles).read_text()) if args.profiles else None
    build_all(args.out, loaded, args.telemetry)
