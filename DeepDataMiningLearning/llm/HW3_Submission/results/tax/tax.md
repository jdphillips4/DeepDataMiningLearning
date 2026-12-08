# Alignment tax: same questions as task 1 (0-shot, limit 300)

## SmolLM2-135M

| model                | benchmark     |   base % |   tuned % |   Δ points |   SE(Δ) unpaired | resolved (|Δ|>2SE)   |
|:---------------------|:--------------|---------:|----------:|-----------:|-----------------:|:---------------------|
| SmolLM2-135M+SFT-r16 | ARC-Easy      |     55.3 |      55.0 |       -0.3 |              4.1 | no                   |
| SmolLM2-135M+SFT-r16 | ARC-Challenge |     27.7 |      27.3 |       -0.3 |              3.6 | no                   |
| SmolLM2-135M+SFT-r16 | HellaSwag     |     43.7 |      45.0 |        1.3 |              4.1 | no                   |
| SmolLM2-135M+SFT-r16 | WinoGrande    |     49.0 |      49.0 |        0.0 |              4.1 | no                   |
| SmolLM2-135M+SFT-r4  | ARC-Easy      |     55.3 |      55.0 |       -0.3 |              4.1 | no                   |
| SmolLM2-135M+SFT-r4  | ARC-Challenge |     27.7 |      28.0 |        0.3 |              3.7 | no                   |
| SmolLM2-135M+SFT-r4  | HellaSwag     |     43.7 |      44.3 |        0.7 |              4.1 | no                   |
| SmolLM2-135M+SFT-r4  | WinoGrande    |     49.0 |      49.0 |        0.0 |              4.1 | no                   |
| SmolLM2-135M+SFT-r64 | ARC-Easy      |     55.3 |      53.3 |       -2.0 |              4.1 | no                   |
| SmolLM2-135M+SFT-r64 | ARC-Challenge |     27.7 |      27.3 |       -0.3 |              3.6 | no                   |
| SmolLM2-135M+SFT-r64 | HellaSwag     |     43.7 |      45.0 |        1.3 |              4.1 | no                   |
| SmolLM2-135M+SFT-r64 | WinoGrande    |     49.0 |      46.7 |       -2.3 |              4.1 | no                   |

## SmolLM2-135M-Instruct

| model                       | benchmark     |   base % |   tuned % |   Δ points |   SE(Δ) unpaired | resolved (|Δ|>2SE)   |
|:----------------------------|:--------------|---------:|----------:|-----------:|-----------------:|:---------------------|
| SmolLM2-135M-Inst+DPO-b0.05 | ARC-Easy      |     44.0 |      44.0 |        0.0 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.05 | ARC-Challenge |     25.3 |      25.3 |        0.0 |              3.6 | no                   |
| SmolLM2-135M-Inst+DPO-b0.05 | HellaSwag     |     45.0 |      45.3 |        0.3 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.05 | WinoGrande    |     50.3 |      50.7 |        0.3 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.1  | ARC-Easy      |     44.0 |      44.0 |        0.0 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.1  | ARC-Challenge |     25.3 |      25.3 |        0.0 |              3.6 | no                   |
| SmolLM2-135M-Inst+DPO-b0.1  | HellaSwag     |     45.0 |      45.3 |        0.3 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.1  | WinoGrande    |     50.3 |      50.7 |        0.3 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.5  | ARC-Easy      |     44.0 |      44.0 |        0.0 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.5  | ARC-Challenge |     25.3 |      25.3 |        0.0 |              3.6 | no                   |
| SmolLM2-135M-Inst+DPO-b0.5  | HellaSwag     |     45.0 |      45.3 |        0.3 |              4.1 | no                   |
| SmolLM2-135M-Inst+DPO-b0.5  | WinoGrande    |     50.3 |      50.7 |        0.3 |              4.1 | no                   |

SE(Δ) treats the two accuracies as independent; because the questions are identical the true SE of the paired difference is smaller (use --log_samples + McNemar for a sharper test).