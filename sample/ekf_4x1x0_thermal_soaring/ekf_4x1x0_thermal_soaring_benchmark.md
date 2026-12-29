The [benchmark](https://github.com/FrancoisCarouge/Kalman/tree/master/benchmark#samples) of the sample, measured with Clang 21.1.8 `Release` on 24 core Intel(R) Core(TM) Ultra 9 275HX:

| Metric | eigen | eigexed |
| :-- | --: | --: |
| `predict` time (ns) | 19.60 ± 2.48 % | 23.59 ± 4.51 % |
| `update` time (ns) | 32.36 ± 0.61 % | 33.97 ± 2.49 % |
| Compile time (s) | 2.47 | 5.13 |
| Flash (B) | 8125 | 7950 |
| RAM (B) | 12 | 12 |
