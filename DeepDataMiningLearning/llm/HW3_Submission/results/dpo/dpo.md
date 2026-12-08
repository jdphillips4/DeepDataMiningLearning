# DPO β sweep (SmolLM2-135M-Instruct, LoRA r16, 800 UltraFeedback pairs, 50 steps x 8)

|   beta |   seeds |   reward acc |   SE (binomial, n pairs) |   z vs 0.5 |   margin (β·Δ) |   Δ log-ratio = margin/β | policy prefers chosen: before→after   |   train min |
|-------:|--------:|-------------:|-------------------------:|-----------:|---------------:|-------------------------:|:--------------------------------------|------------:|
|   0.05 |       1 |        0.67  |                    0.047 |        3.4 |         0.0273 |                   0.5454 | 0.490 → 0.490                         |        31   |
|   0.1  |       1 |        0.665 |                    0.047 |        3.3 |         0.0537 |                   0.5373 | 0.490 → 0.490                         |        36   |
|   0.5  |       1 |        0.66  |                    0.047 |        3.2 |         0.2365 |                   0.4729 | 0.490 → 0.490                         |        42.2 |

reward acc counts ties (|margin|<1e-3) as 0.5. The margin is β times the policy-vs-reference log-ratio difference, so it grows with β by construction; compare Δ log-ratio across β.

Sample descriptors (mean over prompts and seeds):

|                        |   words |   markdown_bold |   distinct_4gram_frac |
|:-----------------------|--------:|----------------:|----------------------:|
| ('after', 'beta0.05')  |    72.4 |             1.2 |                  0.98 |
| ('after', 'beta0.1')   |    72.4 |             1.2 |                  0.98 |
| ('after', 'beta0.5')   |    72.6 |             1.2 |                  0.99 |
| ('before', 'beta0.05') |    80.6 |             1.2 |                  0.94 |
| ('before', 'beta0.1')  |    65.6 |             0.8 |                  1    |
| ('before', 'beta0.5')  |    80.6 |             1.2 |                  0.94 |
