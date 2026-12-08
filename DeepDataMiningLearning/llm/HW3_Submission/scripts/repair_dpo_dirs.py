"""Repair the two DPO run dirs that a leftover Qwen2.5-0.5B job (orphaned at 09:00) wrote into.
Run from DeepDataMiningLearning/llm:   python HW3_Submission/scripts/repair_dpo_dirs.py

Nothing is invented: every repaired file is rebuilt from that run's own records.
 beta0.1_s1337: eval_log.jsonl (emptied at 14:03), train_log.jsonl (17:18) and samples_before.txt (11:51)
                were overwritten by the Qwen job. eval/train logs are rebuilt from the SmolLM run's own
                stdout.log (10:38, intact). samples_before.txt cannot be recovered -> moved aside.
 beta0.5_s1337: config.yaml, meta.json, stdout.log were overwritten at 18:34. config.yaml is regenerated
                with nanolm's own load_config/save_config from the exact sweep overrides of that run;
                the Qwen meta.json/stdout.log are moved aside (originals not recoverable).
Overwritten files are kept with the suffix .qwen_leftover, so the repair is auditable.
"""
import ast
import json
import re
import sys
import os
from pathlib import Path

sys.path.insert(0, os.getcwd())
D = Path("outputs/nanolm/hw3/dpo_beta")


def aside(p: Path):
    if p.exists():
        p.rename(p.with_name(p.name + ".qwen_leftover"))
        print(f"  moved aside: {p}")


# ---- beta0.1
b1 = D / "beta0.1_s1337"
out = (b1 / "stdout.log").read_text()
assert "SmolLM2-135M-Instruct" in out and "[done]" in out, "beta0.1 stdout.log is not the SmolLM run's"
for f in ("eval_log.jsonl", "train_log.jsonl", "samples_before.txt"):
    aside(b1 / f)
ev, tr, step = [], [], 0
for line in out.splitlines():
    m = re.match(r"step\s+(\d+) \| (.*) \| (\d+)s \|", line)
    if m:
        step = int(m.group(1))
        kv = dict(x.rsplit(" ", 1) for x in m.group(2).split(" | "))
        tr.append({"step": step, "time": float(m.group(3)), **{k: float(v) for k, v in kv.items()}})
    if line.startswith("  eval:"):
        ev.append({"step": step, **ast.literal_eval(line.split("eval:", 1)[1].strip())})
    if line.startswith("[eval] after:"):
        ev.append({"step": step, **ast.literal_eval(line.split("after:", 1)[1].strip())})
(b1 / "eval_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ev))
(b1 / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tr))
print(f"  beta0.1: rebuilt eval_log ({len(ev)} rows: steps {[r['step'] for r in ev]}) and train_log ({len(tr)} rows) from stdout.log")
(b1 / "REPAIR_NOTE.txt").write_text(
    "eval_log.jsonl and train_log.jsonl rebuilt from this run's stdout.log (values rounded to 4 decimals there).\n"
    "samples_before.txt was overwritten by a leftover Qwen2.5-0.5B job; the original is not recoverable.\n")

# ---- beta0.5
b5 = D / "beta0.5_s1337"
assert json.loads((b5 / "metrics.json").read_text())["model"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
for f in ("config.yaml", "meta.json", "stdout.log"):
    aside(b5 / f)
from nanolm.config import FTRunConfig, load_config, save_config
ov = ["device=cpu", "model.name=HuggingFaceTB/SmolLM2-135M-Instruct", "train.steps=50", "train.max_time_sec=5000",
      "train.dpo_beta=0.5", "name=beta0.5", "seed=1337", f"run_dir={b5}"]
cfg = load_config("nanolm/configs/part2/P3_dpo.yaml", ov, cls=FTRunConfig)
save_config(cfg, b5 / "config.yaml")
print(f"  beta0.5: regenerated config.yaml ({cfg.model.name}, beta {cfg.train.dpo_beta}, steps {cfg.train.steps})")
(b5 / "REPAIR_NOTE.txt").write_text(
    "config.yaml regenerated with nanolm load_config/save_config from this run's sweep overrides.\n"
    "meta.json and stdout.log were overwritten by a leftover Qwen2.5-0.5B job at 18:34; originals not recoverable.\n"
    "metrics.json, eval_log.jsonl, train_log.jsonl, samples_*.txt and adapter/ are the original files (11:31-11:36).\n")
print("done")
