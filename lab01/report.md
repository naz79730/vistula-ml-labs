# Lab 1: Environment and first system measurements

## Goal
Set up the environment, train two baselines and measure their system cost.

## Method
Breast Cancer Wisconsin, 70/30 stratified split, seed 42. Logistic regression and random forest (100 trees). Training time is the median of 5 runs after 1 warm-up, inference is the median of 100 single samples. Memory is the RSS of the whole Python process. Versions are in results/versions.txt. pyarrow is 15.0.2 instead of 16.1.0 because mlflow 2.14.1 requires pyarrow below 16.

## Results
| model | accuracy | train_ms | infer_ms | size_bytes | size_kb | rss_train_mb | rss_infer_mb |
|---|---|---|---|---|---|---|---|
| logreg | 0.942 | 149.368 | 0.025 | 1103 | 1.077 | 152.266 | 152.266 |
| forest | 0.936 | 73.045 | 1.075 | 290905 | 284.087 | 153.609 | 153.766 |

| Budget | logreg | forest | Reason |
|---|---|---|---|
| Cloud | yes | yes | latency and size far below limits |
| Edge | yes | yes | process memory about 153 MB, latency and size fit |
| Mobile | yes | yes | under 256 MB, under 20 ms, under 10 MB |
| TinyML | no | no | the Python process alone needs far more than 256 KB; the forest file is also over 100 KB |

## Conclusions
1. Logistic regression was a bit more accurate (0.9415 vs 0.9357) and much smaller, so I would pick it.
2. The forest was about 40 times slower for one sample because it has to run 100 trees.
3. For TinyML the model file is not the only problem, the Python runtime itself is too big. The logistic regression weights would need to be moved to C code.
