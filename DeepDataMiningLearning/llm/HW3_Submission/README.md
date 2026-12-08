# HW3 kit (nanolm, Part 3)

1. This folder lives at `DeepDataMiningLearning/llm/HW3_Submission/`, next to `HW2_Submission/` (the configs refer to `../../nanolm/configs/...`).
2. From `DeepDataMiningLearning/llm`:  `bash HW3_Submission/run_hw3.sh`  (or one step at a time: `bash HW3_Submission/run_hw3.sh 1` ... `7`).
   Every step can be resumed: finished runs are skipped. The logs go to `HW3_Submission/logs/`.
3. `HW3_Submission/results/` then holds every table (.md/.csv) and figure. Fill the `[[...]]` placeholders in `REPORT.md`.

| step | what | script / config | rough time (Mac M-series) |
|---|---|---|---|
| 0 | install, FineWeb val shards | - | 5 min |
| 1 | bpb + benchmarks, 4 models | configs/bpb_models.yaml, configs/B2_hw3.yaml | 1-1.5 h |
| 2 | crosscheck, lm_eval, char→token flips | scripts/norm_flip.py | 10 min |
| 3 | SFT, LoRA r ∈ {4,16,64} × 2 seeds | configs/sft_lora_rank.yaml via scripts/ft_sweep.py | ~2 h |
| 4 | DPO, β ∈ {0.05,0.1,0.5} × 2 seeds | configs/dpo_beta.yaml | ~1.2 h |
| 5 | alignment tax (tuned adapters on the benchmarks) | configs/B2_tax.yaml | ~1 h |
| 6 | architecture: params + KV cache (done; results/arch) | scripts/arch_kv.py | seconds |
| 7 | all tables and figures | scripts/analyze_hw3.py | seconds |

Short on time? Run SFT with one seed first (`--seeds 1337`), and DPO with `--seeds 1337`. Then add seed 42.
No library code is modified. `ft_sweep.py` exists only because `nanolm.sweep` launches `nanolm.train`, not `nanolm.finetune`.
