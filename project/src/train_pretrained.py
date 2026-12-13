# same data as train.py, but with a MobileNetV3 small pretrained on ImageNet
# run from repo root after prepare.py and prepare_extra.py
import json
import os
import random
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

R = "project/results/pretrained/"
os.makedirs(R, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"

d = np.load("data/carescan.npz")
e = np.load("data/extra.npz")
classes = [str(c) for c in d["classes"]]


def to_tensor(x):
    return torch.from_numpy(x).float().unsqueeze(1) / 255


Xtr = torch.cat([to_tensor(d["x_train"]), to_tensor(e["x"])])
ytr = torch.cat([torch.from_numpy(d["y_train"]), torch.from_numpy(e["y"])]).long()
Xva, Xte = to_tensor(d["x_val"]), to_tensor(d["x_test"])
yva, yte = torch.from_numpy(d["y_val"]).long(), torch.from_numpy(d["y_test"]).long()


class Net(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.base = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        # small head so the model stays under 5 MB
        self.base.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, len(classes)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        return self.base((x.repeat(1, 3, 1, 1) - self.mean) / self.std)


def augment(x):
    return (x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1))).clamp(0, 1)


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(model(X[i:i + 256].to(device)).argmax(1).cpu())
    return torch.cat(out)


def train(size, seed, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = Net(size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, log = 0, None, []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr) - 127, 128):
            b = order[i:i + 128]
            loss = F.cross_entropy(model(augment(Xtr[b]).to(device)), ytr[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        f1 = f1_score(yva, predict(model, Xva), average="macro")
        log.append(f"epoch {epoch + 1} val macro f1 {f1:.4f}")
        print(f"size {size} seed {seed} {log[-1]}", flush=True)
        if f1 > best:
            best = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best, log


# 1. choose the input size on the validation set
rows = ["input_size,seed,best_val_f1"]
scores = {}
for size in [96, 160]:
    for seed in [42, 1]:
        _, best, _ = train(size, seed, 8)
        scores.setdefault(size, []).append(best)
        rows.append(f"{size},{seed},{best:.3f}")
open(R + "val_comparison.csv", "w").write("\n".join(rows) + "\n")
size = max(scores, key=lambda s: np.mean(scores[s]))
print("chosen size", size)

# 2. final model, test set only once
model, best, log = train(size, 42, 15)
torch.save(model.state_dict(), R + "model.pt")
open(R + "train_log.txt", "w").write("\n".join(log) + "\n")
pred = predict(model, Xte)

is_dn = torch.tensor([c.startswith("do_not") for c in classes])
dn_true = is_dn[yte]
report = classification_report(yte, pred, target_names=classes, digits=3)
open(R + "classification_report.txt", "w").write(report)
print(report)
fig, ax = plt.subplots(figsize=(11, 10))
ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=classes, xticks_rotation=90, ax=ax, colorbar=False)
plt.tight_layout()
plt.savefig(R + "confusion.png", dpi=90)

model = model.cpu().eval()
one = Xte[:1]
times = []
with torch.no_grad():
    for i in range(110):
        start = time.perf_counter()
        model(one)
        times.append((time.perf_counter() - start) * 1000)

metrics = {
    "test_macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
    "test_accuracy": round(float(accuracy_score(yte, pred)), 4),
    "best_val_macro_f1": round(float(best), 4),
    "do_not_read_as_allowed": int((dn_true & ~is_dn[pred]).sum()),
    "do_not_test_samples": int(dn_true.sum()),
    "parameters": sum(p.numel() for p in model.parameters()),
    "size_mb": round(sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1e6, 2),
    "latency_ms_median": round(float(np.median(times[10:])), 3),
    "input_size": size,
    "epochs": 15,
    "seed": 42,
}
json.dump(metrics, open(R + "metrics.json", "w"), indent=2)
print(metrics)
