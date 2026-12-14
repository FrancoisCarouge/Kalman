The [benchmark](https://github.com/FrancoisCarouge/Kalman/tree/master/benchmark#samples) of the sample, measured with Clang 21.1.8 `Release` on 24 core Intel(R) Core(TM) Ultra 9 275HX:

| Metric | mp_units_sparse |
| :-- | --: |
| `predict` time (ns) | 7.30 ± 3.87 % |
| `update` time (ns) | 11.31 ± 5.86 % |
| Compile time (s) | 4.51 |
| Flash (B) | 7121 |
| RAM (B) | 20 |
