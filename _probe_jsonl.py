"""One-off probe: check jsonl success stats and action parsing."""
import json
import re

for step in [0, 100, 200, 400]:
    with open(f"atlas_snapshot_runs/validation/{step}.jsonl", encoding="utf-8") as f:
        lines = f.readlines()
    n_success = sum(json.loads(l).get("traj_success", 0.0) for l in lines)
    print(f"step={step}: n_success={n_success:.0f}/{len(lines)}  acc={n_success/len(lines):.3f}")

with open("atlas_snapshot_runs/validation/400.jsonl", encoding="utf-8") as f:
    d = json.loads(f.readline())
pats = re.findall(r"extracted valid action is \[(.+?)\]", d["output"])
print()
print("line0 (step=400) traj_success=", d["traj_success"])
print("line0 extracted action groups (one per turn):")
for i, p in enumerate(pats):
    print(f"  turn{i}: {p}")

answers = re.findall(r"<answer>\s*(.+?)\s*</answer>", d["output"])
print()
print("all <answer> contents:")
for i, a in enumerate(answers):
    print(f"  a{i}: {a!r}")
