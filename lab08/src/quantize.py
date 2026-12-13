import copy
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.ao.quantization as tq

from data import set_seed, load_tensors
from nets import teacher, student
from compress import evaluate, latency, size_kb

R = "lab08/results/"
torch.backends.quantized.engine = "qnnpack"  # Apple Silicon


def manual_quant(w, bits, per_channel):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        scale = w.abs().flatten(1).max(dim=1).values / qmax
        scale = scale.reshape([-1] + [1] * (w.dim() - 1))
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax - 1, qmax)
    back = q * scale
    return ((w - back) ** 2).mean().item()


def static_quant(model, calib):
    m = nn.Sequential(tq.QuantStub(), *copy.deepcopy(model), tq.DeQuantStub()).eval()
    m.qconfig = tq.get_default_qconfig("qnnpack")
    tq.prepare(m, inplace=True)
    with torch.no_grad():
        for i in range(0, len(calib), 50):
            m(calib[i:i + 50])
    return tq.convert(m)


def to_onnx(model, path):
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), path, input_names=["x"], output_names=["out"],
                      dynamic_axes={"x": {0: "batch"}, "out": {0: "batch"}})


def ort_latency(path, x):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    feed = {"x": x.numpy()}
    sess.run(None, feed)
    times = []
    for i in range(100):
        start = time.perf_counter()
        sess.run(None, feed)
        times.append(time.perf_counter() - start)
    return np.median(times) * 1000


set_seed()
Xtr, ytr, Xte, yte = load_tensors()

base = teacher()
base.load_state_dict(torch.load("lab07/results/teacher.pt"))
pruned = teacher()
pruned.load_state_dict(torch.load("lab07/results/pruned90.pt"))
distilled = student()
distilled.load_state_dict(torch.load("lab07/results/student_kd.pt"))
for m in (base, pruned, distilled):
    m.eval()

w = base[3].weight.detach()
rows = ["bits,per_tensor_mse,per_channel_mse"]
for bits in [8, 4, 2]:
    rows.append(f"{bits},{manual_quant(w, bits, False):.3e},{manual_quant(w, bits, True):.3e}")
open(R + "manual_quant.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

calib = Xtr[torch.randperm(len(Xtr))[:500]]
dynamic = tq.quantize_dynamic(copy.deepcopy(base), {nn.Linear}, dtype=torch.qint8)
variants = {
    "baseline": base,
    "pruned": pruned,
    "distilled": distilled,
    "dynamic_quant": dynamic,
    "static_quant": static_quant(base, calib),
    "pruned_quant": static_quant(pruned, calib),
    "distilled_quant": static_quant(distilled, calib),
}
table = []
for name, m in variants.items():
    table.append({"variant": name, "accuracy": evaluate(m), "size_kb": size_kb(m.state_dict()),
                  "latency_ms": latency(m), "backend": "qnnpack" if "quant" in name else "float32"})
    print(table[-1], flush=True)
df = pd.DataFrame(table)
df.to_csv(R + "variants.csv", index=False)

lines = []
for name, m in [("baseline", base), ("distilled", distilled)]:
    path = R + name + ".onnx"
    to_onnx(m, path)
    x = Xte[:64]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = np.abs(sess.run(None, {"x": x.numpy()})[0] - m(x).numpy()).max()
    lines.append(f"{name}: max diff torch vs onnx {diff:.2e}, onnxruntime latency {ort_latency(path, Xte[:1]):.4f} ms, "
                 f"torch latency {latency(m):.4f} ms")
open(R + "onnx_check.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

for col, fname in [("latency_ms", "acc_vs_latency.png"), ("size_kb", "acc_vs_size.png")]:
    plt.figure()
    plt.scatter(df[col], df.accuracy)
    for i, r in df.iterrows():
        plt.annotate(r.variant, (r[col], r.accuracy), fontsize=8)
    plt.xlabel(col)
    plt.ylabel("accuracy")
    plt.savefig(R + fname)
    plt.close()
