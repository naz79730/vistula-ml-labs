# Lab 9: Benchmarking and acceleration

## Goal
Measure the Lab 7 CNN with a written protocol and find what limits its speed.

## Method
The protocol (results/protocol.md) was written before measuring. Workload is single image inference on the CPU, 10 warm-up runs, 100 repetitions, seed 42. The matmul and add tests used 3 warm-up runs and 20 repetitions. The laptop was on AC power. The 1 minute load average was 3.8 before the run and 4.5 after it, but the 15 minute average was about 11, so the machine was not completely idle.

## Benchmark checklist (Ch. 12.4)
| component | choice |
|---|---|
| task | Fashion-MNIST image classification, inference |
| dataset | Fashion-MNIST test images |
| model | Lab 7 baseline CNN, float32 |
| metrics | latency p50/p95/p99, throughput, energy |
| system | Apple M1, 8 GB, macOS 27, PyTorch 2.3.1 (Accelerate), ONNX Runtime 1.18.0 |
| run rules | warm-up not counted, fixed seed |
| threads | library default (8) for latency and batch tests, 4 for the runtime comparison |

## Results
Single image latency:

| first call | p50 | p95 | p99 |
|---|---|---|---|
| 16.31 ms | 0.236 ms | 0.541 ms | 0.637 ms |

![latency](results/latency_hist.png)

The first call is about 70 times slower than the median (cold start). The histogram has a long tail with a second group around 0.45 to 0.55 ms.

Batch size:

| batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| images/s | 3494 | 3743 | 5043 | 6389 | 4985 | 5343 | 6738 | 8872 |

![batch](results/throughput_batch.png)

Threads (batch of 64):

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| latency ms | 12.82 | 8.63 | 6.61 | 8.84 |
| speedup | 1.00 | 1.49 | 1.94 | 1.45 |

![threads](results/threads.png)

Roofline test:

| test | size | median ms | result |
|---|---|---|---|
| matmul | 128 | 0.0058 | 719 GFLOP/s |
| matmul | 256 | 0.033 | 1021 GFLOP/s |
| matmul | 512 | 0.233 | 1154 GFLOP/s |
| matmul | 1024 | 2.68 | 802 GFLOP/s |
| matmul | 2048 | 20.11 | 854 GFLOP/s |
| add | 20 million | 4.65 | 51.6 GB/s |

Peak values used:
- Memory bandwidth: 68.25 GB/s (M1 specification). The add test reached 76% of it.
- CPU compute: Apple does not publish a FLOP/s number. My estimate for the normal NEON units of the 4 performance cores is 4 x 3.2 GHz x 32 = 410 GFLOP/s. The measured matmul is higher than this because PyTorch uses Apple Accelerate here, which can use the matrix coprocessor (AMX). So 410 is not the real peak of the chip. I take the best measured value, about 1150 GFLOP/s, as the practical peak.

Classification:
- Element-wise add is **memory-bound**. It does 1 operation per 12 bytes, so the processor waits for data.
- Matrix multiplication is **compute-bound**. It does about n/6 operations per byte, which is above the ridge point (1150 / 68 = about 17) for all tested sizes. For n=128 (about 21) it is close to the ridge, and the measured value is lower.

Energy (CodeCarbon, country Poland):

| run | time | energy | CO2 |
|---|---|---|---|
| training, 1 epoch | 18.75 s | 4.17e-05 kWh | 2.64e-05 kg |
| inference, 1 image | 0.18 ms | 3.90e-10 kWh | 2.47e-10 kg |

The inference values are the average of 20000 runs. These are estimates, not measurements: CodeCarbon did not read a power meter, it works from assumed hardware power and an average carbon intensity for the country. The energy of the screen and of other programs is not separated correctly.

PyTorch and ONNX Runtime (5 runs, each the median of 100):

| runtime | mean ms | std ms |
|---|---|---|
| PyTorch | 0.174 | 0.026 |
| ONNX Runtime | 0.102 | 0.039 |

The difference of the means (0.072 ms) is larger than the standard deviation of either runtime, so ONNX Runtime is faster on average. But in one of the 5 runs it was as slow as PyTorch (0.168 ms), and 5 runs is a small sample.

## Conclusions
1. One measurement is not enough. The first call, the median and p99 are very different.
2. More threads is not always better. 4 threads (the number of performance cores) was the best, and even that was far from ideal speedup.
3. Bigger batches gave more throughput, but not smoothly. It dropped at 16 and was still rising at 128, so I did not find where it stops improving.
