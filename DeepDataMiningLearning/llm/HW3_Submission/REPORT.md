# HW3: Working with modern LLMs

*Draft. Text in **[[double brackets]]** is a placeholder: replace it with the number from the file named, then
re-read the sentence around it. If a result contradicts the expectation written here, say so: a well-supported
negative result earns full credit. Delete this note before you submit.*

**Device:** [[e.g. MacBook Pro M2, 16 GB, mps, fp32]] · **git commit:** [[from any run's meta.json]] ·
**Total wall-clock:** [[from `bash HW3_Submission/run_hw3.sh 7`]] · **Software:** torch [[ ]], transformers [[ ]],
lm_eval [[ ]], peft [[ ]].
To reproduce every number: `bash HW3_Submission/run_hw3.sh` (configs are in `HW3_Submission/configs/`, scripts in `HW3_Submission/scripts/`).

---

## 1. Questions and hypotheses

| task | question | hypothesis before running |
|---|---|---|
| 1 | How do ≤0.8B models compare on bpb and on standard benchmarks? | Bpb ranks models by how closely their training data matches FineWeb (SmolLM2 was trained mostly on FineWeb-Edu). For 0-shot log-likelihood scoring, ARC-Challenge, MMLU and WinoGrande sit near chance, and GSM8K separates the Qwen models (math-heavy pre-training) from SmolLM2. |
| 2 | Does our 60-line scorer reproduce lm_eval? What does token normalization change? | The scorers agree exactly (same log-likelihoods). Dividing by tokens instead of characters flips a few percent of answers. The rule is then tokenizer-dependent, and it favours choices made of many cheap sub-word tokens. |
| 3 | Does LoRA rank matter for SFT on 2k Alpaca examples? Is there an alignment tax? | The held-out answer loss is nearly flat in r: 250 steps × 16 examples cannot use the capacity of r = 64. SFT changes format (the model answers, then stops), not knowledge, so 0-shot benchmark scores barely move. |
| 4 | How does β change DPO? | A larger β gives a larger reported margin by construction (the margin = β·Δ). Reward accuracy rises above 0.5 for every β. The policy's own ranking of answers barely changes. Samples change in style, not facts. |
| 5 | What do hybrid-attention layers buy? | A KV cache ~4× smaller than the same model with only full-attention layers, and ~9× smaller than a similar-size dense GQA model at 262k context. |

## 2. Setup

- **Models (task 1):** SmolLM2-135M, SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B-Base. All are base (not instruct) models, run in fp32.
- **Bpb:** `part2/P1_eval_bpb.yaml`. The first 200 FineWeb validation documents (570,218 bytes), non-overlapping 1,024-token windows, each model with its own tokenizer. The score is deterministic, so one run per model.
- **Benchmarks:** `HW3_Submission/configs/B2_hw3.yaml` = `part3/B2_laptop.yaml` + Qwen3-0.6B-Base + WinoGrande.
  - lm_eval, `--seed 1234`, 0-shot log-likelihood scoring for ARC-E/C, HellaSwag, MMLU, WinoGrande.
  - GSM8K: 5-shot, generated, exact match on the final number.
  - `limit` = 300 questions per task (300 per MMLU subject), 100 for GSM8K.
  - SE = $\sqrt{p(1-p)/n}$.
- **Scoring rule (task 2):** SmolLM2-360M, ARC-Easy test set, first 300 questions, fp32.
- **SFT (task 3):** SmolLM2-360M base, LoRA on all attention and MLP projections.
  - 2,000 Alpaca-cleaned examples, 100 held out. 250 steps × 16 examples (2 epochs), lr 2e-4, cosine schedule.
  - **r ∈ {4, 16, 64} with α = 2r**, so the LoRA scale α/r = 2 is fixed and only the rank changes. (With the default α = 32 the scale would go 8 → 2 → 0.5, and the comparison would mix rank with step size.) r = 16 is the tutorial's reference run.
  - Seeds 1337 and 42. The data subset is the same for every seed (`Random(0)` in `finetune.py`); the seed changes the LoRA initialization, dropout and batch order.
- **DPO (task 4):** Qwen2.5-0.5B-Instruct, LoRA r = 16.
  - 800 UltraFeedback pairs with a score gap ≥ 2; 100 held-out test pairs.
  - 100 steps × 8 pairs, lr 5e-5, β ∈ {0.05, 0.1, 0.5}, seeds 1337 and 42.
  - The reference model is the same network with the adapter disabled.
- **Alignment tax:** the seed-1337 adapter of every setting, on the same knowledge tasks with the same limit and seed. The questions are therefore identical to task 1 (`HW3_Submission/configs/B2_tax.yaml`).
- **Compute:** SFT ≈ $6 \cdot N_{\text{active}} \cdot D$ with LoRA still running the full forward/backward: $6 \times 0.36\text{B} \times (4000 \times \sim\!250 \text{ tokens}) \approx$ [[ ]] PFLOP per run.

## 3. Results

### 3.1 Task 1: small models

**Table 1. FineWeb bpb and benchmarks** (`HW3_Submission/results/task1/task1.md`). Accuracy % ± SE; "~" = within 2 SE of chance.

| model | params | val bpb | ARC-E | ARC-C | HellaSwag | MMLU | WinoGrande | GSM8K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 135M | [[ ]] | | | | | | |
| SmolLM2-360M | 362M | [[ ]] | | | | | | |
| Qwen2.5-0.5B | 494M | [[ ]] | | | | | | |
| Qwen3-0.6B-Base | 596M | [[ ]] | | | | | | |
| *chance* | | | 25 | 25 | 25 | 25 | 50 | 0 |
| *n* | | | 300 | 300 | 300 | [[~13k]] | 300 | 100 |

![benchmarks](results/task1/benchmarks.png)

*Figure 1. Accuracy with ±2 SE error bars; the dashed lines mark chance.*

**Comparison with model cards** (`HW3_Submission/results/task1/card_comparison.md`): [[paste table]]. The differences come from how
each number is measured, not from the models:

- **Few-shot setting.** The Qwen2.5 numbers are 5-shot MMLU, 25-shot ARC-C, 10-shot HellaSwag and 5-shot WinoGrande. The Qwen3 report uses 5-shot MMLU and 4-shot chain-of-thought GSM8K. Ours are 0-shot. Few-shot examples teach the *answer format* as well as the task, and that helps small models most.
- **What is scored (MMLU).** Qwen scores the *letter* (A/B/C/D) after showing all four options. lm_eval's `mmlu` does the same. SmolLM2 reports **MMLU-cloze**, which scores the full *answer text*. Small models do much better at cloze than at letter MCF, because mapping an answer to a letter is a skill of its own. That is why SmolLM2's card shows 35.8 (cloze) while our letter-MCF number is [[ ]]. *Expected: our MMLU for the SmolLM2 models near 25%; for Qwen, below its 5-shot card number.*
- **Generated vs. log-likelihood.** GSM8K is generated in both cases, but the Qwen3 report uses 4-shot *chain-of-thought* prompts and its own answer extraction. Ours uses lm_eval's 5-shot prompts with flexible extraction. A format mismatch scores 0 even when the arithmetic is right.
- **Normalization and harness.** SmolLM2 uses lighteval, with its own prompts and length normalization. Our ARC column is acc_norm and lm_eval's acc is in the appendix. §3.2 shows that one character of normalization moves accuracy by points.
- **Chat template / thinking mode.** Not used here: all four are base models scored by log-likelihood. These settings matter for instruct models (Qwen3 thinking vs. non-thinking: MMLU-Pro 29.7 vs. 42.3 for Qwen3.5-0.8B on its card). They also matter for our DPO model in the tax table, whose chat model is scored *without* its template.
- **Sampling noise.** At n = 300, 1 SE ≈ 2.5–2.9 points. A difference of less than ~5 points from a card is not even resolved. The card column "|diff|/SE" says which gaps are.

### 3.2 Task 2: the scoring rule

**Table 2.** ARC-Easy, first 300 questions, SmolLM2-360M fp32 (`HW3_Submission/results/.../crosscheck/norm_flip.md`)

| scorer | acc | acc_norm |
|---|---:|---:|
| lm_eval [[version]] | [[ ]] | [[ ]] |
| `nanolm.benchmarks crosscheck` | [[ ]] | [[ ]] |
| per-question agreement | [[300/300]] | [[300/300]] |
| max \|Δ log-likelihood\| | [[ ]] nats | |

**Characters → tokens.** [[N]] of 300 answers flip ([[x]]%). [[b]] become correct and [[c]] become wrong, for a net change of [[±]] points (exact McNemar p = [[ ]]).

*Why answers flip.* The score of a choice is $\sum_t \log p(\text{token}_t)$. Most of that sum comes from the *first* token of each word: once a word has started, its later sub-word tokens are nearly free. Dividing by the number of tokens therefore **rewards answers that split into many tokens**: rare words and names, numbers, misspellings. The extra near-zero terms pull their per-token average toward 0. Dividing by characters is neutral to how the tokenizer splits a word.

Evidence from our flips: the choices picked by /tokens have [[ ]] chars/token vs. [[ ]] for /chars, i.e. they split into [[more, shorter]] pieces. Token normalization also makes the score **depend on the tokenizer**. The same question and the same answer get different normalizers under SmolLM2's 49k vocabulary and Qwen's 151k vocabulary, so `acc_norm` would no longer compare models on equal terms. This is why lm_eval normalizes by characters (or bytes). For reference, adding the leading space (the bytes rule) flips [[ ]] answers: the 2.3-point effect described in the tutorial.

### 3.3 Task 3: SFT, LoRA rank

**Table 3.** Held-out answer loss, nats/token, mean ± std over 2 seeds (`HW3_Submission/results/sft/sft.md`)

| r | trainable params | before | after | Δ vs r16 (paired p) |
|---:|---:|---:|---:|---:|
| 4 | [[ ]] M | 1.556 | [[ ]] | [[ ]] |
| 16 | [[8.7]] M | 1.556 | [[ ]] | — |
| 64 | [[ ]] M | 1.556 | [[ ]] | [[ ]] |

Seed noise floor: [[ ]] nats. ![sft curves](results/sft/sft_curves.png)

**Samples** (`HW3_Submission/results/sft/samples_before_after.md`, greedy decoding, the same 5 prompts): [[paste 2 prompts, before vs. r16 after]].

Objective descriptors (mean over prompts and seeds):

| | words | "###" continuation | distinct 4-grams |
|---|---:|---:|---:|
| before | [[ ]] | [[ ]] | [[ ]] |
| after | [[ ]] | [[ ]] | [[ ]] |

Expected: before SFT the model keeps writing "### Question 2 …" (it continues the document). After SFT it answers and stops, at every rank. Check the factual answers (Paris/Normandy, "¡Hola!" for "good morning"): SFT does not fix them.

**Alignment tax** (`HW3_Submission/results/tax/tax.md`): [[paste Δ table]].

### 3.4 Task 4: DPO, β

**Table 4.** 100 held-out pairs, 2 seeds (`HW3_Submission/results/dpo/dpo.md`)

| β | reward acc | z vs 0.5 | margin β·Δ | Δ = margin/β | policy prefers chosen, before → after |
|---:|---:|---:|---:|---:|---:|
| 0.05 | [[ ]] | | | | |
| 0.1 | [[ ]] | | | | |
| 0.5 | [[ ]] | | | | |

![dpo](results/dpo/dpo.png)

*Figure 3. Left: reward accuracy, with the band chance ± 2 SE (SE = 0.05 at n = 100). Middle: the margin. Right: the margin divided by β.*

- **The margin grows with β by definition.** Compare Δ = margin/β instead. A small β is a weak KL anchor, so the policy may move *further* from the reference (larger Δ) for the same loss. [[Observed: …]]
- **Reward accuracy vs. the model's own preference.** Reward accuracy measures how the policy moved *relative to the reference*. "Policy prefers chosen" measures whether the model itself ranks the better answer higher, by per-token log-probability. In the tutorial run the first rose from 0.50 to 0.68 while the second moved only from 0.61 to 0.63.
- **Samples:** [[style changes: "Certainly!", markdown bold, length; factual errors that survive]].

### 3.5 Task 5: Qwen3.5-2B vs. Qwen3-1.7B

The numbers come from each `config.json`. Each model is built on the `meta` device (no weights) and its parameters are counted by module (`HW3_Submission/scripts/arch_kv.py`, `HW3_Submission/results/arch/arch_kv.json`). The configs were not edited.

| | **Qwen3.5-2B** (hybrid) | **Qwen3-1.7B** (full attention) |
|---|---|---|
| layers | 24 = 18 Gated DeltaNet + 6 full (`full_attention_interval` 4) | 28 full |
| width / MLP | 2048 / 6144 | 2048 / 6144 |
| full-attn Q / KV heads × head dim | 8 / 2 × 256 (output gate, QK-norm, 25% partial RoPE, θ = 10⁷) | 16 / 8 × 128 (QK-norm, RoPE θ = 10⁶) |
| DeltaNet heads | 16 key + 16 value heads, dimension 128, conv kernel 4 | — |
| vocabulary (tied) | 248,320 | 151,936 |
| native context | 262,144 | 40,960 |

**Parameters per component** (language model only; tied embedding counted once):

| component | Qwen3.5-2B | per layer | Qwen3-1.7B | per layer |
|---|---:|---:|---:|---:|
| embedding | **508.6M (27.0%)** | | 311.2M (18.1%) | |
| full attention | 88.1M (4.7%) | 14.7M | 352.3M (20.5%) | 12.6M |
| linear attention (Gated DeltaNet) | 379.1M (20.1%) | 21.1M | — | |
| MLP (SwiGLU, 3·2048·6144) | 906.0M (48.1%) | 37.7M | 1,057.0M (61.4%) | 37.7M |
| **total** | **1,881.8M** | | **1,720.6M** | |
| non-embedding | 1,373.3M | | 1,409.4M | |

The totals agree with the published sizes: Qwen3-1.7B = 1.7B total, 1.4B non-embedding. The "2B" of Qwen3.5-2B is 1.88B of language model plus a vision encoder (24 layers, width 1024) and one MTP layer, neither counted here.

Hand checks:
- **Full-attention layer:** q_proj 2048 → 8·256·**2** (query + output gate) = 8.39M; k, v 2048 → 512, 1.05M each; o_proj 4.19M. Total 14.7M.
- **DeltaNet layer:** in_proj_qkvz 2048 → 4·2048 = 16.8M; out_proj 4.19M; plus the β/α gates, conv and decay parameters. Total 21.1M.

The two models have the same width and MLP and almost the same non-embedding size. The hybrid spends its parameters on a larger vocabulary and on DeltaNet projections instead of on more attention layers.

**KV cache, batch 1, bf16**

$\text{KV} = 2 \times L_{\text{full}} \times n_{kv} \times d_{\text{head}} \times T \times 2\,\text{B}$. Per token: 2·6·2·256·2 B = **12 KiB** (Qwen3.5-2B) vs. 2·28·8·128·2 B = **112 KiB** (Qwen3-1.7B).

| context | Qwen3.5-2B (6 full layers) | same model if all 24 layers were full | Qwen3-1.7B |
|---:|---:|---:|---:|
| 32k | **384 MiB** + 18.6 MiB DeltaNet state | 1.50 GiB | 3.50 GiB |
| 262k | **3.00 GiB** + 18.6 MiB | 12.0 GiB | 28.0 GiB (and beyond its 40k native context) |

The DeltaNet state is 18 layers × (16 heads × 128 × 128 × 4 B, fp32, + a 3-step conv buffer) = 18.6 MiB, the same at any context length.

![arch](results/arch/arch_kv.png)

*Figure 4. Left: parameters per component. Right: cache size vs. context length.*

## 4. Analysis: answers to the questions

**Which benchmarks are near or below chance for small models, and what does that imply?**
[[Fill from Table 1: list every cell marked "~".]]

*Expected:* WinoGrande (50% chance; SmolLM2's card itself shows 51–53%), ARC-Challenge for the 135M model, MMLU in letter format for both SmolLM2 models, and GSM8K for SmolLM2 (card: 1.4% and 3.2%, i.e. 1–3 of our 100 questions).

What this implies:
- **The difference between two models is not resolved.** Near chance, two models' scores differ by less than 2 SE ≈ 5–7 points at n = 300. Such a benchmark cannot rank them, however different the models are.
- **The score measures the format, not the skill.** Near-chance letter-MMLU and the much higher cloze-MMLU on the same model show that the scoring format, not knowledge, is the bottleneck. The same holds for GSM8K: a small model that cannot produce the answer format scores 0 even if it has partial skill.
- **Use benchmarks that resolve small models.** For small models, use tasks above chance (ARC-Easy, HellaSwag, cloze-format MMLU), more questions (the full test sets: SE ≈ 1 point), or a continuous metric such as bpb or per-choice log-likelihood margins. Report SE and chance next to every number. A ranking computed from near-chance tasks is noise.

**What did SFT and DPO change, and what didn't they change?**
- *SFT changed:* the held-out answer loss, 1.556 → [[ ]] nats/token, at every rank. The share of samples that run on with a new "### …" section went from [[ ]] to [[ ]]. Answer length fell from [[ ]] to [[ ]] words.
- *SFT didn't change:* the benchmark scores (tax table: Δ [[ ]], all within 2 SE except [[ ]]); the factual errors in the samples; and, within noise, the loss across ranks (r4 vs. r64: Δ = [[ ]], against a noise floor of [[ ]]). A rank of 4 (≈ [[2.2]]M parameters) is already enough capacity for 2,000 examples. More rank adds parameters that the data cannot fill.
- *DPO changed:* the implicit reward accuracy, 0.50 → [[ ]] (z = [[ ]]), and the policy-vs-reference log-ratio gap Δ = [[ ]] nats.
- *DPO didn't change:* the model's own preference for the chosen answer ([[0.61 → 0.63]], within the 0.05 SE); the benchmark scores ([[ ]]); and the facts in the samples. The samples changed in style ([[ ]]).
- In one sentence: post-training on a few thousand examples moves *format and style* measurably and leaves *knowledge* where pre-training put it.

**Why do hybrid-attention models exist? (quantitatively)**
1. **Memory.** At 262k context, Qwen3.5-2B needs 3.0 GiB of cache. With all 24 layers as full attention it would need 12 GiB (4×), and the dense Qwen3-1.7B needs 28 GiB (9.3×), more than most GPUs hold *in addition to* 3.5 GiB of weights. The 18 DeltaNet layers add a fixed 18.6 MiB at any length.
2. **Decode bandwidth.** Each new token reads all the weights *and* the whole KV cache. At 262k, that is 3.5 + 3.0 GiB ≈ 58 ms/token for Qwen3.5-2B on a 120 GB/s laptop memory bus, vs. 3.2 + 28 GiB ≈ 280 ms/token for Qwen3-1.7B. At 32k: 35 vs. 60 ms.
3. **Prefill compute.** Causal attention costs ≈ $2T^2 \cdot n_q d_{\text{head}}$ FLOPs per layer; the weights cost $2NT$.
   - At T = 262k, attention is 1.7 PFLOP (6 layers) vs. 7.9 PFLOP (28 layers).
   - That is 2.3× the weight FLOPs for the hybrid vs. 10.7× for the dense model.
   - DeltaNet layers cost O(T) (≈ $T \cdot H \cdot d_k d_v$).
4. **Why not all linear?** A fixed-size state must compress the whole past, so exact recall from far back degrades. Keeping 1 full-attention layer in 4 keeps exact retrieval at a quarter of the KV cost.

The parameter count is *not* the reason. Both models have ≈1.4B non-embedding parameters. Hybrid layers change the inference cost that grows with context, not the model size.

**Bug or negative result?** [[For every surprise, say which, with evidence.]] For example: "r = 64 is not better. This is a genuine negative result, not a bug: the training loss falls faster with r = 64 ([[ ]]), so the adapter does learn; the held-out loss does not follow."

## 5. Conclusion and limitations

- Small models are best compared on bpb and on above-chance tasks, with SE reported. Several standard benchmarks cannot resolve them.
- Our scorer reproduces lm_eval exactly. The normalization choice alone moves [[N]] answers.
- SFT and DPO on a few thousand examples change behaviour, not knowledge, and leave benchmarks within noise.
- Hybrid attention cuts the long-context cache 4–9× at equal size.

**Limitations:**
- Subsampled benchmarks (n = 300 per task, 100 for GSM8K).
- 2 seeds per setting.
- One SFT data size and one base model.
- The tax was measured on one adapter per setting, with an unpaired (conservative) SE.
- Our chat model was scored without its chat template.
- Task 5 is analytical: no long-context run was performed.

## Appendix

- A1. Full lm_eval table, including ARC acc vs. acc_norm and the MMLU subject n (`results/task1/benchmarks_long.csv`).
- A2. All before/after samples (`results/sft/samples_before_after.md`, `results/dpo/samples_before_after.md`).
- A3. The flipped questions (`norm_flip.md`).
- A4. Commands: `HW3_Submission/run_hw3.sh`. Configs: `HW3_Submission/configs/*.yaml`.
