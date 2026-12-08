# SFT study: LoRA rank (SmolLM2-360M, Alpaca 2000 ex., 250 steps x 16)

| setting   |   seeds |   trainable_M |   before nll |   after nll |   after ppl |   train min |   peak GB |
|:----------|--------:|--------------:|-------------:|------------:|------------:|------------:|----------:|
| r4        |       1 |       1.22112 |       1.7969 |      1.6109 |       5.007 |        89.5 |         0 |
| r16       |       1 |       4.88448 |       1.7969 |      1.5955 |       4.931 |        93.1 |         0 |
| r64       |       1 |      19.5379  |       1.7969 |      1.583  |       4.869 |        90.6 |         0 |

| comparison   | Δ after nll   |   paired p (n seeds) |
|:-------------|:--------------|---------------------:|
| r4 − r16     | +nan          |                  nan |
| r64 − r16    | +nan          |                  nan |

Seed noise floor (median within-setting std of after nll): nan nats/token -> differences below ~nan are 'not resolved'.

Sample descriptors (mean over the 5 prompts and seeds; greedy, 128 new tokens):

|                   |   words |   has_### |   markdown_bold |   distinct_4gram_frac |
|:------------------|--------:|----------:|----------------:|----------------------:|
| ('after', 'r16')  |    45.6 |         0 |               0 |                  0.88 |
| ('after', 'r4')   |    39.6 |         0 |               0 |                  0.85 |
| ('after', 'r64')  |    47.4 |         0 |               0 |                  0.85 |
| ('before', 'r16') |    15   |         0 |               0 |                  0.9  |
| ('before', 'r4')  |    15   |         0 |               0 |                  0.9  |
| ('before', 'r64') |    15   |         0 |               0 |                  0.9  |
