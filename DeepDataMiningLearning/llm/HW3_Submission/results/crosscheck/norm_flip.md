# Char vs token normalization from lm_eval's logged log-likelihoods (HuggingFaceTB/SmolLM2-360M, ARC-Easy, n=300)

| rule | accuracy | SE |
|---|---:|---:|
| acc (sum log p) | 0.6833 | 0.0269 |
| acc_norm (/chars) = lm_eval | 0.6633 | 0.0273 |
| acc_norm (/tokens) | 0.6233 | 0.0280 |
| acc_norm (/bytes incl. space) | 0.6867 | 0.0268 |

- recomputed rules match lm_eval's per-question acc: 300/300, acc_norm: 300/300
- chars -> tokens: **76 / 300** answers flip (25.3%); now correct 23, were correct 35, net -12 (-4.00 points), exact McNemar p = 0.148
- tokens in the choice picked: /tokens 4.78 vs /chars 3.67
- chars per token of the choice picked: /tokens 4.50 vs /chars 7.02
- raw -> chars flips: 85; chars -> bytes(+space) flips: 7

## first flipped questions
- To express the distance between the Milky Way galaxy and other galaxies, the most appropriate unit o
  - gold: 'light-year.' (ll -7.65, 11 ch, 4 tok; /ch -0.695, /tok -1.912)
  - /chars: 'astronomical unit.' (ll -7.82, 18 ch, 3 tok; /ch -0.434, /tok -2.605)
  - /tokens: 'light-year.' (ll -7.65, 11 ch, 4 tok; /ch -0.695, /tok -1.912)
- Plants use sunlight to make
  - gold: 'food.' (ll -8.69, 5 ch, 2 tok; /ch -1.738, /tok -4.346)
  - /chars: 'minerals.' (ll -13.56, 9 ch, 2 tok; /ch -1.507, /tok -6.781)
  - /tokens: 'food.' (ll -8.69, 5 ch, 2 tok; /ch -1.738, /tok -4.346)
- Using a softball bat to hit a softball is an example of using which simple machine?
  - gold: 'lever' (ll -3.51, 5 ch, 1 tok; /ch -0.702, /tok -3.511)
  - /chars: 'inclined plane' (ll -5.72, 14 ch, 2 tok; /ch -0.409, /tok -2.860)
  - /tokens: 'wheel and axle' (ll -7.48, 14 ch, 3 tok; /ch -0.534, /tok -2.493)
- Which is a statement about climate?
  - gold: 'The average high temperature in May is 20°C.' (ll -26.33, 44 ch, 13 tok; /ch -0.598, /tok -2.025)
  - /chars: 'The average temperature yesterday was 15°C.' (ll -24.44, 43 ch, 11 tok; /ch -0.568, /tok -2.222)
  - /tokens: 'The average high temperature in May is 20°C.' (ll -26.33, 44 ch, 13 tok; /ch -0.598, /tok -2.025)
- Which factor is most likely to cause the number of rabbits living in an area to increase?
  - gold: 'fewer predators' (ll -11.44, 15 ch, 2 tok; /ch -0.762, /tok -5.718)
  - /chars: 'fewer predators' (ll -11.44, 15 ch, 2 tok; /ch -0.762, /tok -5.718)
  - /tokens: 'lack of shelter' (ll -15.90, 15 ch, 3 tok; /ch -1.060, /tok -5.300)
- What causes sound?
  - gold: 'vibrations' (ll -9.83, 10 ch, 1 tok; /ch -0.983, /tok -9.828)
  - /chars: 'vibrations' (ll -9.83, 10 ch, 1 tok; /ch -0.983, /tok -9.828)
  - /tokens: 'x-rays' (ll -15.66, 6 ch, 3 tok; /ch -2.609, /tok -5.219)
- When white, fluffy clouds appear in Massachusetts, the weather that day will MOST LIKELY be
  - gold: 'fair.' (ll -9.64, 5 ch, 2 tok; /ch -1.929, /tok -4.822)
  - /chars: 'stormy.' (ll -7.64, 7 ch, 2 tok; /ch -1.091, /tok -3.820)
  - /tokens: 'rainy.' (ll -7.19, 6 ch, 2 tok; /ch -1.198, /tok -3.593)
- During science class, a teacher explains that the samples the students are studying are made of two 
  - gold: 'rocks' (ll -6.80, 5 ch, 1 tok; /ch -1.361, /tok -6.803)
  - /chars: 'elements' (ll -8.38, 8 ch, 1 tok; /ch -1.047, /tok -8.379)
  - /tokens: 'rocks' (ll -6.80, 5 ch, 1 tok; /ch -1.361, /tok -6.803)
