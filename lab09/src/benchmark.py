import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker

from data import set_seed, load_tensors
from nets import teacher

R = "lab09/results/"
set_seed()
Xtr, ytr, Xte, yte = load_tensors()
model = teacher()
model.load_state_dict(torch.load("lab07/results/teacher.pt"))
model.eval()


def measure(fn, warmup=10, reps=100):
    for i in range(warmup):
        fn()
    times = []
    for i in range(reps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return np.array(times) * 1000


def plot(x, y, xlabel, ylabel, name, ideal=None):
    plt.figure()
    plt.plot(x, y, marker="o", label="measured")
    if ideal is not None:
        plt.plot(x, ideal, linestyle="--", label="ideal")
        plt.legend()
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(R + name)
    plt.close()


torch.set_grad_enabled(False)
one = Xte[:1]

# cold start and percentiles
start = time.perf_counter()
model(one)
cold = (time.perf_counter() - start) * 1000
t = measure(lambda: model(one))
p = np.percentile(t, [50, 95, 99])
open(R + "latency.txt", "w").write(f"first call {cold:.4f} ms\np50 {p[0]:.4f} ms\np95 {p[1]:.4f} ms\np99 {p[2]:.4f} ms\n")
print(open(R + "latency.txt").read())
plt.figure()
plt.hist(t, bins=30)
plt.xlabel("latency ms")
plt.ylabel("count")
plt.savefig(R + "latency_hist.png")
plt.close()

rows = []
for bs in [1, 2, 4, 8, 16, 32, 64, 128]:
    x = Xte[:bs]
    ms = np.median(measure(lambda: model(x)))
    rows.append({"batch": bs, "latency_ms": ms, "images_per_s": bs / ms * 1000})
df = pd.DataFrame(rows)
df.to_csv(R + "batch.csv", index=False)
print(df)
plot(df.batch, df.images_per_s, "batch size", "images / s", "throughput_batch.png")

cores = os.cpu_count()
rows = []
x = Xte[:64]
for n in sorted({1, 2, 4, 8, cores}):
    torch.set_num_threads(n)
    rows.append({"threads": n, "latency_ms": np.median(measure(lambda: model(x)))})
torch.set_num_threads(4)
df = pd.DataFrame(rows)
df["speedup"] = df.latency_ms.iloc[0] / df.latency_ms
df.to_csv(R + "threads.csv", index=False)
print(df)
plot(df.threads, df.speedup, "threads", "speedup", "threads.png", ideal=df.threads)

rows = []
for n in [128, 256, 512, 1024, 2048]:
    a, b = torch.randn(n, n), torch.randn(n, n)
    ms = np.median(measure(lambda: a @ b, 3, 20))
    rows.append({"op": "matmul", "n": n, "median_ms": ms, "gflops": 2 * n ** 3 / (ms / 1000) / 1e9})
N = 20_000_000
a, b = torch.randn(N), torch.randn(N)
c = torch.empty(N)
ms = np.median(measure(lambda: torch.add(a, b, out=c), 3, 20))
rows.append({"op": "add", "n": N, "median_ms": ms, "bandwidth_gb_s": 3 * 4 * N / (ms / 1000) / 1e9})
pd.DataFrame(rows).to_csv(R + "roofline.csv", index=False)
print(pd.DataFrame(rows))

# energy
lines = []
for name, fn, count in [
    ("training 1 epoch", None, 1),
    ("inference", lambda: model(one), 20000),
]:
    tracker = OfflineEmissionsTracker(country_iso_code="POL", log_level="error", save_to_file=False)
    if fn is None:
        torch.set_grad_enabled(True)
        net = teacher()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        tracker.start()
        for i in range(0, len(Xtr), 128):
            opt.zero_grad()
            F.cross_entropy(net(Xtr[i:i + 128]), ytr[i:i + 128]).backward()
            opt.step()
        tracker.stop()
        torch.set_grad_enabled(False)
    else:
        tracker.start()
        for i in range(count):
            fn()
        tracker.stop()
    d = tracker.final_emissions_data
    lines.append(f"{name}: {d.duration:.2f} s, energy {d.energy_consumed / count:.3e} kWh, CO2 {d.emissions / count:.3e} kg (per run)")
open(R + "energy.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# pytorch vs onnx runtime, 5 runs each
torch.onnx.export(model, one, R + "model.onnx", input_names=["x"], output_names=["out"])
sess = ort.InferenceSession(R + "model.onnx", providers=["CPUExecutionProvider"])
feed = {"x": one.numpy()}
rows = []
for run in range(5):
    rows.append({"run": run + 1, "pytorch_ms": np.median(measure(lambda: model(one))),
                 "onnxruntime_ms": np.median(measure(lambda: sess.run(None, feed)))})
df = pd.DataFrame(rows)
df.to_csv(R + "runtimes.csv", index=False)
print(df)
print(df.mean(), df.std())
