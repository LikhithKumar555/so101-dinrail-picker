# Camera model ablation (30 views x 12 blocks, paired)

| Configuration | Graspable | 95 % CI | blue blocks | dark blocks | grey blocks |
|---|---|---|---|---|---|
| clean render (`none`) | 86.4 % | 81.7 - 90.6 | 98 % | 75 % | 86 % |
| tone only (`tone`) | 76.4 % | 69.7 - 82.5 | 92 % | 53 % | 78 % |
| blur only (`blur`) | 82.5 % | 76.4 - 87.8 | 92 % | 77 % | 82 % |
| noise only (`noise`) | 73.1 % | 65.6 - 80.0 | 72 % | 68 % | 75 % |
| all but tone (`blur+noise`) | 73.1 % | 67.2 - 79.2 | 67 % | 65 % | 77 % |
| all but blur (`tone+noise`) | 56.7 % | 49.4 - 63.6 | 37 % | 55 % | 62 % |
| all but noise (`tone+blur`) | 69.7 % | 61.9 - 76.7 | 87 % | 52 % | 70 % |
| full model (`tone+blur+noise`) | 51.7 % | 45.3 - 58.1 | 33 % | 47 % | 57 % |

| Part | Cost alone (points) | 95 % CI | Gain if left out (points) | 95 % CI |
|---|---|---|---|---|
| tone | +10.0 | +6.1 .. +14.2 | +21.4 | +16.1 .. +26.7 |
| noise | +13.3 | +6.1 .. +21.1 | +18.1 | +13.9 .. +22.2 |
| blur | +3.9 | +1.4 .. +6.7 | +5.0 | +1.9 .. +8.1 |

Interaction tone x noise (TN - T - N + clean): -6.4 points (95 % CI -14.5 .. +2.8); negative = together worse than the sum.

CIs: cluster bootstrap over the 30 views (2000 resamples).
