set -x
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_DEACTIVATE_ASYNC_LOAD=1 TOKENIZERS_PARALLELISM=false
P="from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM; import torch; torch.backends.mps.is_available=lambda: False"
M=HuggingFaceTB/SmolLM2-360M
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml --seeds 1337 2>&1 | tee HW3_Submission/logs/4_dpo.log
python -c "$P; from nanolm.benchmarks import crosscheck; print(crosscheck('$M', limit=300))" 2>&1 | tee HW3_Submission/logs/2_crosscheck.log
python -c "$P; import sys, runpy; sys.argv=['norm_flip.py','$M','--limit','300','--verify','--lm-eval-dir','outputs/nanolm/hw3/crosscheck/lm_eval']; runpy.run_path('HW3_Submission/scripts/norm_flip.py', run_name='__main__')" 2>&1 | tee HW3_Submission/logs/2_norm_flip.log
python -m nanolm.benchmarks run -c HW3_Submission/configs/B2_tax.yaml 2>&1 | tee HW3_Submission/logs/5_tax.log
bash HW3_Submission/run_hw3.sh 6
bash HW3_Submission/run_hw3.sh 7
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/sft_lora_rank.yaml --seeds 42 2>&1 | tee -a HW3_Submission/logs/3_sft.log
bash HW3_Submission/run_hw3.sh 7
python HW3_Submission/scripts/ft_sweep.py HW3_Submission/configs/dpo_beta.yaml --seeds 42 2>&1 | tee -a HW3_Submission/logs/4_dpo.log
bash HW3_Submission/run_hw3.sh 7
