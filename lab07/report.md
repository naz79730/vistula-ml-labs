# Lab 7: Compression: pruning and distillation

## Goal
Make a Fashion-MNIST CNN smaller with pruning and knowledge distillation.

## Method
Teacher has about 1.03M parameters, student about 98k. Magnitude pruning (global and per layer) and filter pruning by L2 norm, each with 3 epochs of fine tuning. Distillation with T=4, alpha=0.5. Sparse size = non zero values plus int32 positions. Energy is a CodeCarbon estimate.

## Results
Pruning:

| type | sparsity | accuracy | latency_ms | dense_kb | sparse_kb |
|---|---|---|---|---|---|
| global | 0 | 0.9225 | 0.2754 | 4009.9375 | 8016.2363 |
| global | 0.25 | 0.9249 | 0.2128 | 4009.9375 | 6013.4238 |
| global | 0.5 | 0.9225 | 0.2225 | 4009.9375 | 4010.6738 |
| global | 0.75 | 0.9227 | 0.3111 | 4009.9375 | 2007.9238 |
| global | 0.9 | 0.9237 | 0.1886 | 4009.9375 | 806.1738 |
| global | 0.95 | 0.9186 | 0.3749 | 4009.9375 | 405.7988 |
| per_layer | 0 | 0.9225 | 0.3088 | 4009.9375 | 8016.2363 |
| per_layer | 0.25 | 0.9244 | 0.3964 | 4009.9375 | 6013.4238 |
| per_layer | 0.5 | 0.9247 | 0.1911 | 4009.9375 | 4010.6113 |
| per_layer | 0.75 | 0.9163 | 0.2906 | 4009.9375 | 2007.7988 |
| per_layer | 0.9 | 0.9017 | 0.3052 | 4009.9375 | 806.1738 |
| per_layer | 0.95 | 0.8707 | 0.44 | 4009.9375 | 405.5488 |
| structured | 0.1 | 0.9234 | 0.292 | 3629.5625 | - |
| structured | 0.25 | 0.9222 | 0.1814 | 2998.125 | - |
| structured | 0.5 | 0.9206 | 0.1857 | 1995.1875 | - |

![sparsity](results/sparsity_curve.png)

Summary (data: 60000 training images for all):

| model | accuracy | params | nonzero_params | size_kb | latency_ms | macs | train_images | energy_mj_per_image |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.9144 | 1025866 | 1025866 | 4009.9375 | 0.1951 | 4845184 | 60000 | 0.6683 |
| pruned_90 | 0.9237 | 1025866 | 102970 | 4009.9375 | 0.1925 | 4845184 | 60000 | 0.6689 |
| student_plain | 0.8956 | 97706 | 97706 | 384.375 | 0.1168 | 687584 | 60000 | 0.2532 |
| student_distilled | 0.8987 | 97706 | 97706 | 384.375 | 0.1051 | 687584 | 60000 | 0.2527 |

## Conclusions
1. Global pruning kept accuracy even at 95 percent sparsity. The fine tuned models can be above the baseline partly because they got 3 extra epochs.
2. Unstructured pruning did not make inference faster or the dense file smaller, because zeros are still multiplied. Sparse storage is only smaller above 50 percent sparsity.
3. The student is about 10 times smaller and faster. Distillation helped only a little (0.8956 to 0.8987), which is close to normal run to run variation.
