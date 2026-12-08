# SFT study: LoRA rank (SmolLM2-360M, Alpaca 2000 ex., 250 steps x 16)

| setting   |   seeds |   trainable_M | before nll      | after nll       |   after ppl |   train min |   peak GB |
|:----------|--------:|--------------:|:----------------|:----------------|------------:|------------:|----------:|
| r4        |       2 |       1.22112 | 1.7969 ± 0.0000 | 1.6119 ± 0.0014 |       5.012 |        91.5 |         0 |
| r16       |       2 |       4.88448 | 1.7969 ± 0.0000 | 1.5947 ± 0.0012 |       4.927 |        90.9 |         0 |
| r64       |       2 |      19.5379  | 1.7969 ± 0.0000 | 1.5832 ± 0.0004 |       4.871 |        92.3 |         0 |

| comparison   |   Δ after nll |   paired p (n seeds) |
|:-------------|--------------:|---------------------:|
| r4 − r16     |        0.0172 |                0.066 |
| r64 − r16    |       -0.0115 |                0.06  |

Seed noise floor (median within-setting std of after nll): 0.0012 nats/token -> differences below ~0.0023 are 'not resolved'.

Sample descriptors (mean over the 5 prompts and seeds; greedy, 128 new tokens):

|                   |   words |   has_### |   markdown_bold |   distinct_4gram_frac |
|:------------------|--------:|----------:|----------------:|----------------------:|
| ('after', 'r16')  |    49   |         0 |               0 |                  0.84 |
| ('after', 'r4')   |    51.8 |         0 |               0 |                  0.79 |
| ('after', 'r64')  |    59.9 |         0 |               0 |                  0.71 |
| ('before', 'r16') |    15   |         0 |               0 |                  0.9  |
| ('before', 'r4')  |    15   |         0 |               0 |                  0.9  |
| ('before', 'r64') |    15   |         0 |               0 |                  0.9  |
