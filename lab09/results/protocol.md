# Benchmark protocol (written before measuring)

- Workload: single sample inference, Fashion-MNIST CNN (Lab 7 baseline), CPU
- Metrics: latency percentiles (p50, p95, p99) and throughput (images/s)
- Warm-up: 10 runs, not counted
- Repetitions: 100
- Seed: 42
- Conditions: laptop on AC power, no other heavy work started during the run, wait for 1 min load average below 4 before starting, same Python environment. Normal macOS background programs may still be running.
- Hardware: Apple M1, 8 GB RAM
