set -x
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
NOMPS="import torch; torch.backends.mps.is_available=lambda: False"   # makes the scripts pick the CPU
M=HuggingFaceTB/SmolLM2-360M
# step 2: scoring rule, on CPU
python -c "$NOMPS; from nanolm.benchmarks import main; main(['crosscheck','$M','--limit','300'])" 2>&1 | tee HW3_Submission/logs/2_crosscheck.log
python -m lm_eval --model hf --model_args pretrained=$M,dtype=float32 --tasks arc_easy --num_fewshot 0 --limit 300 \
  --batch_size 8 --log_samples --seed 1234 --device cpu --output_path outputs/nanolm/hw3/crosscheck/lm_eval 2>&1 | tee HW3_Submission/logs/2_lm_eval.log
python -c "$NOMPS; import sys, runpy; sys.argv=['norm_flip.py','$M','--limit','300','--verify','--lm-eval-dir','outputs/nanolm/hw3/crosscheck/lm_eval']; runpy.run_path('HW3_Submission/scripts/norm_flip.py', run_name='__main__')" 2>&1 | tee HW3_Submission/logs/2_norm_flip.log
# steps 3-4: one seed first
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --seeds 1337 2>&1 | tee HW3_Submission/logs/3_sft.log
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml --seeds 1337 2>&1 | tee HW3_Submission/logs/4_dpo.log
# step 5: alignment tax
python -m nanolm.benchmarks run -c HW3_Submission/configs/B2_tax.yaml 2>&1 | tee HW3_Submission/logs/5_tax.log
# steps 6-7
bash HW3_Submission/run_hw3.sh 6
bash HW3_Submission/run_hw3.sh 7
# second seed, if the night is long enough (analysis is re-run at the end)
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --seeds 42 2>&1 | tee -a HW3_Submission/logs/3_sft.log
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml --seeds 42 2>&1 | tee -a HW3_Submission/logs/4_dpo.log
bash HW3_Submission/run_hw3.sh 7
