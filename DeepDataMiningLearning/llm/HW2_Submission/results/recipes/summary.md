metric: `val_bpb` (lower is better)

```
                    n_seeds  val_bpb_mean  val_bpb_std  params_M  train_min  delta_vs_gpt2_textbook  paired_p
name                                                                                                         
plus_muon                 2        1.9719       0.0198    3.4081    25.9688                 -0.5175    0.0139
plus_wsd_adamw            2        2.0417       0.0017    3.4081    25.8886                 -0.4477    0.0022
plus_swiglu               2        2.0669       0.0029    3.4081    25.9665                 -0.4225    0.0010
plus_swiglu_lr5e-4        2        2.1519       0.0045    3.4081    25.6194                 -0.3375    0.0009
plus_rmsnorm_rope         2        2.1528       0.0090    3.4102    25.5744                 -0.3366    0.0172
gpt2_textbook             2        2.4894       0.0038    3.6838    25.4649                  0.0000       NaN
```
