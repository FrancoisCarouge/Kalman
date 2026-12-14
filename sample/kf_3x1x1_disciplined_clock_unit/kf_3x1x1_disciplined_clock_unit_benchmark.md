The [benchmark](https://github.com/FrancoisCarouge/Kalman/tree/master/benchmark#samples) of the sample, measured with Clang 21.1.8 `Release` on 24 core Intel(R) Core(TM) Ultra 9 275HX:

| Metric | mp_units_eigen |
| :-- | --: |
| `predict` time (ns) | 17.24 ± 5.56 % |
| `update` time (ns) | 37.22 ± 0.99 % |
| Compile time (s) | 8.58 |
| Flash (B) | 9365 |
| RAM (B) | 20 |
