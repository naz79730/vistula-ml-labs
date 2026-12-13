# Lab 8: Quantization and export

## Goal
Quantize the models and export to ONNX.

## Method
Symmetric quantization by hand on the second conv weight. Dynamic and static quantization with qnnpack (Apple Silicon), static calibrated on 500 random training images, so activation ranges match real data. Latency is for one image.

## Results
Manual quantization error:

| bits | per_tensor_mse | per_channel_mse |
|---|---|---|
| 8 | 1.026e-06 | 3.530e-07 |
| 4 | 3.426e-04 | 1.150e-04 |
| 2 | 4.644e-03 | 3.541e-03 |

| variant | accuracy | size_kb | latency_ms | backend |
|---|---|---|---|---|
| baseline | 0.9144 | 4009.9375 | 0.2039 | float32 |
| pruned | 0.9237 | 4009.9375 | 0.2252 | float32 |
| distilled | 0.8987 | 384.375 | 0.1081 | float32 |
| dynamic_quant | 0.915 | 1061.9238 | 0.5136 | qnnpack |
| static_quant | 0.9149 | 1008.7812 | 0.5699 | qnnpack |
| pruned_quant | 0.923 | 1008.7812 | 0.5774 | qnnpack |
| distilled_quant | 0.897 | 101.5312 | 0.4647 | qnnpack |

ONNX:
```
baseline: max diff torch vs onnx 7.63e-06, onnxruntime latency 0.0771 ms, torch latency 0.2056 ms
distilled: max diff torch vs onnx 6.68e-06, onnxruntime latency 0.0285 ms, torch latency 0.1497 ms
```

![latency](results/acc_vs_latency.png)
![size](results/acc_vs_size.png)

## Conclusions
1. Per channel scaling gives lower error than per tensor. 8 bit error is very small, 2 bit is large.
2. Static quantization made the files about 4 times smaller with no real accuracy loss, but on this Mac it was slower than float for these small models.
3. Deploy: Cloud the pruned or baseline float model, Edge and Mobile the distilled model with ONNX Runtime. For TinyML distilled+quant is closest, but 101.5 KB is still just over the 100 KB limit and it needs a smaller runtime.
