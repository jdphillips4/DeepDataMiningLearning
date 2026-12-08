set -x
export HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
python -m nanolm.benchmarks run -c HW3_Submission/configs/B2_tax.yaml 2>&1 | tee HW3_Submission/logs/5_tax.log
bash HW3_Submission/run_hw3.sh 6
bash HW3_Submission/run_hw3.sh 7
HF_HUB_OFFLINE=1 python HW3_Submission/scripts/norm_flip.py HuggingFaceTB/SmolLM2-360M --limit 300 --verify --lm-eval-dir outputs/nanolm/hw3/crosscheck/lm_eval 2>&1 | tee HW3_Submission/logs/2_norm_flip.log
bash HW3_Submission/run_hw3.sh 7
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --seeds 42 2>&1 | tee -a HW3_Submission/logs/3_sft.log
bash HW3_Submission/run_hw3.sh 7
