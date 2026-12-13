# Lab 3: Architectures and their costs

## Goal
Compare an MLP, a CNN and a small attention model.

## Method
Fashion-MNIST, 55k/5k/10k, 5 epochs of Adam (lr 0.001, batch 128). I used the layer sizes from the manual. With these sizes the parameter counts are 235k, 20k and 72k, so they do not all fall in the 100-150k target. For attention I added a position embedding. FLOPs = 2 x MACs.

## Results
| model | params | thop_macs | thop_flops_2x | latency_b1_ms | latency_b128_ms | test_accuracy |
|---|---|---|---|---|---|---|
| mlp | 235146 | 234752 | 469504 | 0.031 | 0.197 | 0.879 |
| cnn | 20490 | 1031744 | 2063488 | 0.188 | 7.887 | 0.887 |
| attention | 71818 | 50816 | 101632 | 0.343 | 7.491 | 0.859 |

Hand calculation and thop:
```
hand: Linear 784->256 = 401408
hand: Conv2d 1->16, 28x28, k=3 = 225792
hand: Attention QKV projections (seq 16, d 64) = 393216
hand: Attention scores = 32768
hand: Attention scores x values = 32768
hand: Attention output projection = 131072
thop (x2): linear = 401408
thop (x2): conv = 225792
thop (x2): attention block = 0
```

![params](results/acc_vs_params.png)
![latency](results/acc_vs_latency.png)

## Conclusions
1. The CNN was the most cost effective: best accuracy (0.887) with the fewest parameters, because the same small filters are reused over the image.
2. Hand calculated FLOPs match thop for Linear and Conv2d. thop shows 0 for the attention block because it has no counting rule for MultiheadAttention, so the hand number is needed there.
3. The MLP was the fastest even though it is the biggest, because it is a few large matrix multiplications with sequential memory access. FLOPs or parameters alone do not predict latency.
