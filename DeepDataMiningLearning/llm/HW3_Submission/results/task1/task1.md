## FineWeb bits-per-byte (200 val docs, 1024-token windows)

| model           | hf                         |   params_M |   val_bpb |   bytes_per_token |   loss_per_token |   eval_docs |   eval_bytes |   eval_min |
|:----------------|:---------------------------|-----------:|----------:|------------------:|-----------------:|------------:|-------------:|-----------:|
| SmolLM2-360M    | HuggingFaceTB/SmolLM2-360M |   361.8211 |    0.9279 |            4.4431 |           2.8576 |         200 |       570218 |     4.5167 |
| Qwen2.5-0.5B    | Qwen/Qwen2.5-0.5B          |   494.0328 |    0.9510 |            4.5651 |           3.0094 |         200 |       570218 |     4.6317 |
| Qwen3-0.6B-Base | Qwen/Qwen3-0.6B-Base       |   596.0499 |    0.9528 |            4.5651 |           3.0148 |         200 |       570218 |     7.7650 |
| SmolLM2-135M    | HuggingFaceTB/SmolLM2-135M |   134.5150 |    1.0098 |            4.4431 |           3.1098 |         200 |       570218 |     1.7317 |

## Benchmarks (lm_eval, accuracy % ± SE = sqrt(p(1-p)/n); '~' = within 2 SE of chance)

Metrics: ARC/HellaSwag acc_norm, MMLU/WinoGrande acc (0-shot), GSM8K exact match flexible-extract (5-shot).

| model         | ARC-Easy   | ARC-Challenge   | HellaSwag   | MMLU         | WinoGrande   | GSM8K       |
|:--------------|:-----------|:----------------|:------------|:-------------|:-------------|:------------|
| Qwen2.5-0.5B  | 57.0 ± 2.9 | 32.7 ± 2.7      | 49.7 ± 2.9  | 49.5 ± 0.5   | 54.3 ± 2.9 ~ | 34.0 ± 4.7  |
| SmolLM2-135M  | 55.3 ± 2.9 | 27.7 ± 2.6 ~    | 43.7 ± 2.9  | 24.3 ± 0.4 ~ | 49.0 ± 2.9 ~ | 2.0 ± 1.4 ~ |
| SmolLM2-360M  | 66.3 ± 2.7 | 36.3 ± 2.8      | 55.3 ± 2.9  | 26.2 ± 0.4   | 58.0 ± 2.8   | 5.0 ± 2.2   |
| *chance*      | 25         | 25              | 25          | 25           | 50           | 0           |
| *n questions* | 300        | 300             | 300         | 10908        | 300          | 100         |

ARC acc vs acc_norm (%):

| model        |   ARC-Challenge |   ARC-Challenge acc |   ARC-Easy |   ARC-Easy acc |
|:-------------|----------------:|--------------------:|-----------:|---------------:|
| Qwen2.5-0.5B |            32.7 |                27.3 |       57   |           59.7 |
| SmolLM2-135M |            27.7 |                22.7 |       55.3 |           58.3 |
| SmolLM2-360M |            36.3 |                32   |       66.3 |           68.3 |

## Our numbers vs. model cards

Ours: 0-shot log-likelihood (GSM8K 5-shot generative), limit 300 / 100.

| model        | benchmark             |   card % | card setting                      |   ours % |   ours SE |   ours − card |   |diff|/SE |
|:-------------|:----------------------|---------:|:----------------------------------|---------:|----------:|--------------:|------------:|
| SmolLM2-135M | HellaSwag             |     42.1 | 0-shot, lighteval                 |     43.7 |       2.9 |           1.6 |         0.5 |
| SmolLM2-135M | ARC avg(E,C) acc_norm |     43.9 | 0-shot, avg(E,C), lighteval       |     41.5 |       1.9 |          -2.4 |         1.2 |
| SmolLM2-135M | MMLU                  |     31.5 | 0-shot cloze (scores answer text) |     24.3 |       0.4 |          -7.2 |        17.6 |
| SmolLM2-135M | WinoGrande            |     51.3 | 0-shot                            |     49.0 |       2.9 |          -2.3 |         0.8 |
| SmolLM2-135M | GSM8K                 |      1.4 | 5-shot                            |      2.0 |       1.4 |           0.6 |         0.4 |
| SmolLM2-360M | HellaSwag             |     54.5 | 0-shot, lighteval                 |     55.3 |       2.9 |           0.8 |         0.3 |
| SmolLM2-360M | ARC avg(E,C) acc_norm |     53.0 | 0-shot, avg(E,C), lighteval       |     51.3 |       1.9 |          -1.7 |         0.9 |
| SmolLM2-360M | MMLU                  |     35.8 | 0-shot cloze (scores answer text) |     26.2 |       0.4 |          -9.6 |        22.7 |
| SmolLM2-360M | WinoGrande            |     52.5 | 0-shot                            |     58.0 |       2.8 |           5.5 |         1.9 |
| SmolLM2-360M | GSM8K                 |      3.2 | 5-shot                            |      5.0 |       2.2 |           1.8 |         0.8 |
| Qwen2.5-0.5B | MMLU                  |     47.5 | 5-shot, letter (MCF)              |     49.5 |       0.5 |           2.0 |         4.2 |
| Qwen2.5-0.5B | ARC-Challenge         |     35.6 | 25-shot                           |     32.7 |       2.7 |          -2.9 |         1.1 |
| Qwen2.5-0.5B | HellaSwag             |     52.1 | 10-shot                           |     49.7 |       2.9 |          -2.4 |         0.8 |
| Qwen2.5-0.5B | WinoGrande            |     56.3 | 5-shot                            |     54.3 |       2.9 |          -2.0 |         0.7 |
| Qwen2.5-0.5B | GSM8K                 |     41.6 | 4-shot                            |     34.0 |       4.7 |          -7.6 |         1.6 |
