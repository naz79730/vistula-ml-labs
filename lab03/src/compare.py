import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from thop import profile
from torchinfo import summary

from data import set_seed, load_data, accuracy
from models import MLP, CNN, Attention


def latency(model, batch, repeats):
    model.eval()
    x = torch.randn(batch, 1, 28, 28)
    times = []
    with torch.no_grad():
        model(x)
        for i in range(repeats):
            start = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - start)
    return np.median(times) * 1000


set_seed()
train, val, test = load_data()
train_loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True)
val_loader = torch.utils.data.DataLoader(val, batch_size=512)
test_loader = torch.utils.data.DataLoader(test, batch_size=512)

rows = []
for name, cls in [("mlp", MLP), ("cnn", CNN), ("attention", Attention)]:
    set_seed()
    model = cls()
    params = summary(model, input_size=(1, 1, 28, 28), verbose=0).total_params
    macs, _ = profile(cls(), inputs=(torch.randn(1, 1, 28, 28),), verbose=False)
    lat1 = latency(model, 1, 100)
    lat128 = latency(model, 128, 20)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(5):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
        print(name, "epoch", epoch + 1, "val acc", accuracy(model, val_loader))
    acc = accuracy(model, test_loader)
    torch.save(model.state_dict(), f"lab03/results/{name}.pt")
    rows.append({"model": name, "params": params, "thop_macs": macs, "thop_flops_2x": 2 * macs,
                 "latency_b1_ms": lat1, "latency_b128_ms": lat128, "test_accuracy": acc})

df = pd.DataFrame(rows)
df.to_csv("lab03/results/compare.csv", index=False)
print(df.T)

# hand calculated flops for one layer of each type
hand = [
    ("Linear 784->256", 2 * 784 * 256),
    ("Conv2d 1->16, 28x28, k=3", 2 * 3 * 3 * 1 * 16 * 28 * 28),
    ("Attention QKV projections (seq 16, d 64)", 2 * 16 * 64 * 3 * 64),
    ("Attention scores", 2 * 16 * 16 * 64),
    ("Attention scores x values", 2 * 16 * 16 * 64),
    ("Attention output projection", 2 * 16 * 64 * 64),
]
x1 = torch.randn(1, 784)
x2 = torch.randn(1, 1, 28, 28)
linear_thop = 2 * profile(nn.Linear(784, 256), inputs=(x1,), verbose=False)[0]
conv_thop = 2 * profile(nn.Conv2d(1, 16, 3, padding=1), inputs=(x2,), verbose=False)[0]
att = nn.MultiheadAttention(64, 4, batch_first=True)
x3 = torch.randn(1, 16, 64)
att_thop = 2 * profile(att, inputs=(x3, x3, x3), verbose=False)[0]
with open("lab03/results/flops.txt", "w") as f:
    for n, v in hand:
        f.write(f"hand: {n} = {int(v)}\n")
    f.write(f"thop (x2): linear = {int(linear_thop)}\nthop (x2): conv = {int(conv_thop)}\n")
    f.write(f"thop (x2): attention block = {int(att_thop)}\n")
print(open("lab03/results/flops.txt").read())

for col, fname in [("params", "acc_vs_params.png"), ("latency_b1_ms", "acc_vs_latency.png")]:
    plt.figure()
    plt.scatter(df[col], df["test_accuracy"])
    for i, r in df.iterrows():
        plt.annotate(r["model"], (r[col], r["test_accuracy"]))
    plt.xlabel(col)
    plt.ylabel("test accuracy")
    plt.savefig("lab03/results/" + fname)
    plt.close()
