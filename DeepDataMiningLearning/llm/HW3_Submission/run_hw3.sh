#!/usr/bin/env bash
# HW3 end-to-end. Run from DeepDataMiningLearning/llm with the kit copied to ./hw3:
#   bash HW3_Submission/run_hw3.sh            # everything, in order (resumable: finished runs are skipped)
#   bash HW3_Submission/run_hw3.sh 3          # only step 3
# Times are rough guesses for an Apple-Silicon Mac / small NVIDIA GPU; CPU-only is several x slower.
# 8 GB machine: add  --set model.name=HuggingFaceTB/SmolLM2-135M  to the SFT line (and say so in the report).
set -euo pipefail
STEP="${1:-all}"
run() { [[ "$STEP" == "all" || "$STEP" == "$1" ]]; }
mkdir -p HW3_Submission/logs

if run 0; then   # ---- setup (~5 min, 309 MB of FineWeb shards for the bpb evaluation)
  pip install -q transformers peft datasets lm_eval tabulate scipy matplotlib pandas
  [[ -d data/golf/fineweb10B_sp1024 ]] || python -m nanolm.prepare --golf-shards 1 --dest data/golf
  python -c "import nanolm, torch; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available(), 'cuda', torch.cuda.is_available())"
fi

if run 1; then   # ---- task 1: bpb (~10 min) + benchmarks (~45-90 min)
  python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/bpb_models.yaml          2>&1 | tee HW3_Submission/logs/1_bpb.log
  python -m nanolm.benchmarks run -c HW3_Submission/configs/B2_hw3.yaml           2>&1 | tee HW3_Submission/logs/1_bench.log
  python -m nanolm.benchmarks summary outputs/nanolm/benchmarks/hw3_base
fi

if run 2; then   # ---- task 2: scoring rule (~10 min)
  M=HuggingFaceTB/SmolLM2-360M
  python -m nanolm.benchmarks crosscheck $M --limit 300                 2>&1 | tee HW3_Submission/logs/2_crosscheck.log
  python -m lm_eval --model hf --model_args pretrained=$M,dtype=float32 --tasks arc_easy --num_fewshot 0 \
      --limit 300 --batch_size 8 --log_samples --seed 1234 \
      --output_path outputs/nanolm/hw3/crosscheck/lm_eval              2>&1 | tee HW3_Submission/logs/2_lm_eval.log
  python HW3_Submission/scripts/norm_flip.py $M --limit 300 --verify \
      --lm-eval-dir outputs/nanolm/hw3/crosscheck/lm_eval              2>&1 | tee HW3_Submission/logs/2_norm_flip.log
fi

if run 3; then   # ---- task 3: SFT LoRA-rank study, 3 ranks x 2 seeds (~2 h)
  python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml        2>&1 | tee HW3_Submission/logs/3_sft.log
fi

if run 4; then   # ---- task 4: DPO beta sweep, 3 betas x 2 seeds (~1.2 h)
  python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml             2>&1 | tee HW3_Submission/logs/4_dpo.log
fi

if run 5; then   # ---- alignment tax: benchmarks of the tuned models (~1 h)
  python -m nanolm.benchmarks run -c HW3_Submission/configs/B2_tax.yaml           2>&1 | tee HW3_Submission/logs/5_tax.log
fi

if run 6; then   # ---- task 5: architecture (seconds, no weights)
  python HW3_Submission/scripts/arch_kv.py --out HW3_Submission/results/arch                 2>&1 | tee HW3_Submission/logs/6_arch.log
fi

if run 7; then   # ---- all tables + figures, and resolved per-run configs (same layout as HW2_Submission)
  python -m nanolm.benchmarks summary outputs/nanolm/benchmarks/hw3_tax || true
  python - <<'EOF2'
import glob, shutil, os
for f in glob.glob("outputs/nanolm/hw3/*/*/config.yaml"):
    exp, run = f.split("/")[-3], f.split("/")[-2]
    os.makedirs(f"HW3_Submission/configs/{exp}", exist_ok=True)
    shutil.copy(f, f"HW3_Submission/configs/{exp}/{run}.yaml")
for root in ("hw3_base", "hw3_tax"):
    src = f"outputs/nanolm/benchmarks/{root}"
    if os.path.isdir(src):
        os.makedirs(f"HW3_Submission/results/{root}", exist_ok=True)
        for f in glob.glob(f"{src}/summary.csv"):
            shutil.copy(f, f"HW3_Submission/results/{root}/summary.csv")
x = "outputs/nanolm/hw3/crosscheck/norm_flip.md"
if os.path.exists(x):
    os.makedirs("HW3_Submission/results/crosscheck", exist_ok=True); shutil.copy(x, "HW3_Submission/results/crosscheck/")
print("copied resolved configs and summaries into HW3_Submission/")
EOF2
  python HW3_Submission/scripts/analyze_hw3.py --out HW3_Submission/results                  2>&1 | tee HW3_Submission/logs/7_analyze.log
  echo "device / git / wall-clock for the report:"
  python - <<'EOF'
import json, glob
for f in sorted(glob.glob("outputs/nanolm/hw3/*/*/meta.json"))[:1]:
    m = json.load(open(f)); print("git:", m.get("git"), "| device:", m.get("device"), "| platform:", m.get("platform"))
tot = 0
for f in glob.glob("outputs/nanolm/hw3/*/*/metrics.json"):
    m = json.load(open(f)); tot += m.get("train_time_sec", 0) + m.get("eval_time_sec", 0)
print(f"fine-tuning + bpb compute: {tot/3600:.2f} h")
EOF
fi
