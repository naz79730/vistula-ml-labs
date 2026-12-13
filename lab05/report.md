# Lab 5: Frameworks and automatic differentiation

## Goal
Write a small autograd engine and compare eager and traced execution.

## Method
A Value class with add, multiply, power, ReLU, sigmoid and log; backward uses a topological sort. Tiny 2-8-1 network on two moons (first 200 points, 30 epochs, full batch), same data for PyTorch. Times are medians.

## Results
```
max diff vs autograd: 0.00e+00
max diff vs numerical: 1.07e-09
my engine: loss 0.2747 acc 0.8550 median time 1.8881 s
pytorch: loss 0.3081 acc 0.8500 median time 0.0050 s
graph(%self.1 : __torch__.torch.nn.modules.container.Sequential,
      %input.1 : Float(32, 64, strides=[64, 1], requires_grad=0, device=cpu)):
  %_2 : __torch__.torch.nn.modules.linear.___torch_mangle_0.Linear = prim::GetAttr[name="2"](%self.1)
  %_1 : __torch__.torch.nn.modules.activation.ReLU = prim::GetAttr[name="1"](%self.1)
  %_0 : __torch__.torch.nn.modules.linear.Linear = prim::GetAttr[name="0"](%self.1)
  %33 : Tensor = prim::CallMethod[name="forward"](%_0, %input.1)
  %34 : Tensor = prim::CallMethod[name="forward"](%_1, %33)
  %35 : Tensor = prim::CallMethod[name="forward"](%_2, %34)
  return (%35)

eager 0.0180 ms
traced 0.0191 ms
torch.compile not supported here: BackendCompilerFailed
a: shape (2000, 2000) dtype torch.float32 contiguous True sum-of-rows 0.191 ms, add 1.306 ms
a.t(): shape (2000, 2000) dtype torch.float32 contiguous False sum-of-rows 0.441 ms, add 1.177 ms
a.t().contiguous(): shape (2000, 2000) dtype torch.float32 contiguous True sum-of-rows 0.199 ms, add 1.162 ms
```

## Conclusions
1. My engine gives the same gradients as PyTorch (difference 0) and agrees with numerical gradients.
2. It is hundreds of times slower because it creates a Python object for every number, PyTorch works on whole tensors.
3. Tracing did not help for this small model and torch.compile failed here. Compilation should help more for big or repeated graphs. A non contiguous view made the row sum about 2 times slower.
