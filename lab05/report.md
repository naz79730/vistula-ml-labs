# Lab 5: Frameworks and automatic differentiation

## Goal
Write a small autograd engine and compare eager and traced execution.

## Method
A Value class with add, multiply, power, ReLU, sigmoid and log; backward uses a topological sort. Tiny 2-8-1 network on two moons (all 1000 points, 30 epochs, full batch), same data for PyTorch. Times are medians.

## Results
| check | value |
|---|---|
| max difference vs PyTorch autograd | 0 |
| max difference vs numerical gradient | 1.07e-09 |

| training, 30 epochs on 1000 points | loss | accuracy | median time of 5 runs (s) |
|---|---|---|---|
| my engine | 0.2790 | 0.866 | 13.80 |
| PyTorch | 0.3135 | 0.852 | 0.005 |

The two start from different random weights, so loss and accuracy are not exactly the same.

| mode | median time (ms) |
|---|---|
| eager | 0.0162 |
| traced | 0.0145 |
| torch.compile | not supported here (BackendCompilerFailed) |

The traced graph is printed in results/output.txt.

| tensor, 2000 x 2000 float32 | contiguous | row sum (ms) | add (ms) |
|---|---|---|---|
| a | yes | 0.284 | 1.129 |
| a.t() | no | 0.414 | 1.106 |
| a.t().contiguous() | yes | 0.179 | 1.158 |

## Conclusions
1. My engine gives the same gradients as PyTorch (difference 0) and agrees with numerical gradients.
2. It is thousands of times slower because it creates a Python object for every number, PyTorch works on whole tensors.
3. Tracing made almost no difference for this small model and torch.compile failed here. Compilation should help more for big or repeated graphs. A non contiguous view made the row sum about 1.5 to 2 times slower.
