import argparse
import json
from pathlib import Path
import time

from performance_lab import planned_rounds

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--preset", required=True)
args = parser.parse_args()

run_dir = Path(args.out)
expected = planned_rounds(args.preset)
counts = {}
completed = 0

for path in (run_dir / "checkpoints").rglob("*.json"):
    try:
        obj = json.loads(path.read_text())
        n = len(obj["rows"])
    except (ValueError, KeyError, OSError, TypeError):
        continue
    phase = path.relative_to(run_dir / "checkpoints").parts[0]
    counts[phase] = counts.get(phase, 0) + n
    completed += n

print(f"Progresso: {100 * completed / expected:.2f}% | {completed}/{expected} rounds", flush=True)
print(" | ".join(f"{key}: {counts.get(key, 0)}" for key in ("ablation", "tune", "holdout")), flush=True)

manifest = run_dir / "manifest.json"
if completed and manifest.exists():
    elapsed = max(0, time.time() - manifest.stat().st_mtime)
    projected = elapsed * (expected - completed) / completed
    print(f"Tempo decorrido: {elapsed / 60:.1f} min | restante estimado: {projected / 60:.1f} min", flush=True)
