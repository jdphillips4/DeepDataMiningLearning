"""Seeds x settings for `nanolm.finetune` (nanolm.sweep only launches nanolm.train).

    python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml            # run everything
    python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --dry-run  # show the commands
    python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml --only beta0.1 --seeds 1337
    python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --set model.name=HuggingFaceTB/SmolLM2-135M

Same sweep-file format as nanolm.sweep (name / base / seeds / common / runs). Each run is one
`python -m nanolm.finetune` process writing to <out_root>/<name>/<run>_s<seed>/. Runs whose
metrics.json exists are skipped, so re-running the command resumes an interrupted sweep.
The library code is not modified: every setting is a config override.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="extra overrides for every run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.sweep)
    spec = yaml.safe_load(path.read_text())
    base = (path.parent / spec["base"]).resolve()
    if not base.exists():
        raise SystemExit(f"base config {base} not found (copy the kit to DeepDataMiningLearning/llm/HW3_Submission/)")
    root = Path(spec.get("out_root", "outputs/nanolm/hw3")) / spec["name"]
    seeds = args.seeds or spec.get("seeds") or [1337]
    jobs = []
    for run in spec["runs"]:
        if args.only and run["name"] not in args.only:
            continue
        for seed in seeds:
            ov = {**(spec.get("common") or {}), **(run.get("overrides") or {})}
            run_dir = root / f"{run['name']}_s{seed}"
            cmd = [sys.executable, "-m", "nanolm.finetune", "-c", str(base),
                   *[f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in ov.items()],
                   *args.set, f"name={run['name']}", f"seed={seed}", f"run_dir={run_dir}"]
            jobs.append((run["name"], seed, run_dir, cmd))

    root.mkdir(parents=True, exist_ok=True)
    (root / "sweep.yaml").write_text(path.read_text())
    todo = [j for j in jobs if not (j[2] / "metrics.json").exists()]
    print(f"[ft_sweep] {spec['name']}: {len(jobs)} runs, {len(jobs) - len(todo)} done -> {root}")
    for name, seed, run_dir, cmd in todo:
        print("   ", " ".join(cmd[1:]))
    if args.dry_run:
        return
    t0, failed = time.time(), []
    for name, seed, run_dir, cmd in todo:
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[ft_sweep] start {name} s{seed}  ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
        with open(run_dir / "stdout.log", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = rc == 0 and (run_dir / "metrics.json").exists()
        if not ok:
            failed.append(run_dir)
        print(f"[ft_sweep] {'done' if ok else 'FAIL'} {name} s{seed}"
              + ("" if ok else f" -> see {run_dir / 'stdout.log'}"), flush=True)
    print(f"[ft_sweep] finished in {(time.time() - t0) / 60:.1f} min, {len(failed)} failed")


if __name__ == "__main__":
    main()
