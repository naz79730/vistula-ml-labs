# Lab 2: A neural network from scratch

## Goal
Implement a two hidden layer network with NumPy and check the gradients.

## Method
Digits dataset scaled by 16, 70/30 stratified split. 64-W-W-10 with ReLU and softmax, weights from N(0, 0.01) (variance 0.01), batch 32, 50 epochs. Gradient check on 10 random weights with step 1e-5; only weights with gradient above 1e-5 are picked, because for near zero gradients the numerical slope is mostly rounding noise.

## Results
Gradient check:
```
untrained loss 2.3199
layer 1 [12,9] analytic=-2.13180977e-04 numeric=-2.13180984e-04 error=1.68e-08
layer 2 [3,4] analytic=-9.95822916e-04 numeric=-9.95822891e-04 error=1.25e-08
layer 3 [7,6] analytic=2.69383793e-03 numeric=2.69383793e-03 error=1.01e-09
layer 1 [49,11] analytic=-2.21045654e-04 numeric=-2.21045648e-04 error=1.22e-08
layer 2 [3,1] analytic=-7.70380150e-04 numeric=-7.70380137e-04 error=8.46e-09
layer 3 [1,2] analytic=-2.96898266e-03 numeric=-2.96898268e-03 error=3.11e-09
layer 1 [21,2] analytic=6.33091073e-04 numeric=6.33091068e-04 error=3.42e-09
layer 2 [2,6] analytic=1.46254304e-03 numeric=1.46254304e-03 error=6.15e-10
layer 3 [5,0] analytic=-3.93605177e-03 numeric=-3.93605177e-03 error=6.28e-10
layer 1 [59,1] analytic=-1.05441279e-02 numeric=-1.05441279e-02 error=1.50e-10
passed 10/10
```

| width | lr | final_loss | test_accuracy |
|---|---|---|---|
| 16 | 0.001 | 2.2931 | 0.2167 |
| 16 | 0.01 | 1.3254 | 0.5685 |
| 16 | 0.1 | 0.0684 | 0.9481 |
| 64 | 0.001 | 2.1672 | 0.3574 |
| 64 | 0.01 | 0.2965 | 0.9 |
| 64 | 0.1 | 0.0141 | 0.9611 |

![loss](results/loss_curves.png)

Timing (ms, batch 32):

| width | forward_ms | backward_ms |
|---|---|---|
| 16 | 0.01773 | 0.0185 |
| 64 | 0.03348 | 0.04246 |

## Conclusions
1. The learning rate mattered most. 0.1 worked best, 0.001 was too slow to learn in 50 epochs.
2. Width 64 was better than 16 for every learning rate (best 0.9611).
3. Backward is slower than forward because it does more matrix multiplications (it needs the error for each layer and the weight gradients).
