# Lab 6: Training pipelines and project proposal

## Goal
Make training configurable from one YAML file, log it with MLflow and study the bottlenecks.

## Method
Best model from Lab 3 (CNN). Config in src/config.yaml, runs are logged with MLflow. Each study changes one setting.

## Results
Profile of one epoch:

| part | seconds | percent |
|---|---|---|
| data_loading | 4.23 | 24.4 |
| forward | 3.58 | 20.64 |
| backward | 9.33 | 53.76 |
| optimizer | 0.21 | 1.2 |

Workers:

| num_workers | load_only_s | train_samples_per_s |
|---|---|---|
| 0 | 3.3 | 2938.5 |
| 1 | 7.4 | 3032.8 |
| 2 | 8.3 | 2757.8 |
| 4 | 12.3 | 2254.1 |
| 8 | 25.2 | 1434.2 |

![workers](results/workers.png)

Batch size (5 epochs):

| batch_size | samples_per_s | peak_rss_mb | val_acc |
|---|---|---|---|
| 32 | 3219.5812 | 425.0156 | 0.9004 |
| 64 | 3628.3685 | 404.4531 | 0.9044 |
| 128 | 3672.8508 | 428.0312 | 0.8972 |
| 256 | 3888.9158 | 470.1562 | 0.8926 |
| 512 | 4126.0571 | 473.9844 | 0.8816 |

Schedulers (10 epochs):

| optimizer | scheduler | val_acc | loss |
|---|---|---|---|
| adam | step | 0.901 | 0.2329 |
| adam | cosine | 0.9068 | 0.2138 |
| adam | plateau | 0.9018 | 0.2079 |
| sgd | step | 0.9 | 0.2438 |
| sgd | cosine | 0.9052 | 0.2259 |
| sgd | plateau | 0.9008 | 0.223 |

Batch 256 vs 64 x 4 accumulation:

| epoch | loss_256 | val_256 | loss_64x4 | val_64x4 |
|---|---|---|---|---|
| 1 | 0.6175 | 0.855 | 0.6175 | 0.8542 |
| 2 | 0.3818 | 0.87 | 0.3818 | 0.8686 |
| 3 | 0.3385 | 0.869 | 0.3385 | 0.8686 |
| 4 | 0.3114 | 0.8862 | 0.3115 | 0.8862 |
| 5 | 0.2937 | 0.8926 | 0.2936 | 0.8916 |

Resume at epoch 3:

| epoch | loss_full | loss_resumed | val_full | val_resumed |
|---|---|---|---|---|
| 1 | 0.5295 | 0.5295 | 0.8478 | 0.8478 |
| 2 | 0.351 | 0.351 | 0.8706 | 0.8706 |
| 3 | 0.305 | 0.305 | 0.8876 | 0.8876 |
| 4 | 0.2794 | 0.2794 | 0.8852 | 0.8852 |
| 5 | 0.2625 | 0.2625 | 0.8972 | 0.8972 |

![resume](results/resume.png)

## Conclusions
1. Backward takes about half of the time. Data loading is about a quarter.
2. More workers did not help: the data is small and starting processes costs more than it saves. Bigger batches were faster but a bit less accurate.
3. Adam with cosine gave the best accuracy (0.9068). Gradient accumulation behaved almost the same as batch 256 and resuming gave the same curve.
