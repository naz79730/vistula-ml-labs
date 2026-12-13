# baseline CNN for the care symbols
import json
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

SEED = 42
EPOCHS = 20
R = "project/results/"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"

d = np.load("data/carescan.npz")
classes = [str(c) for c in d["classes"]]


def to_tensor(x):
    return torch.from_numpy(x).float().unsqueeze(1) / 255


Xtr, Xva, Xte = to_tensor(d["x_train"]), to_tensor(d["x_val"]), to_tensor(d["x_test"])
ytr, yva, yte = [torch.from_numpy(d["y_" + s]).long() for s in ["train", "val", "test"]]

# extra data sets (prepare_extra.py) are added to the training set only
e = np.load("data/extra.npz")
Xtr = torch.cat([Xtr, to_tensor(e["x"])])
ytr = torch.cat([ytr, torch.from_numpy(e["y"]).long()])
print("training crops:", len(Xtr))


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))


def make_model():
    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten(),
                         nn.Linear(128 * 8 * 8, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, len(classes)))


def augment(x):
    # only brightness. the dataset already has rotated and noisy copies,
    # extra rotation and shift made the validation score much worse
    return (x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1))).clamp(0, 1)


def predict(model, X):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(model(X[i:i + 256].to(device)).argmax(1).cpu())
    return torch.cat(out)


model = make_model().to(device)
params = sum(p.numel() for p in model.parameters())
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

best = 0
log = []
for epoch in range(EPOCHS):
    model.train()
    order = torch.randperm(len(Xtr))
    total = 0
    for i in range(0, len(Xtr), 128):
        b = order[i:i + 128]
        x = augment(Xtr[b]).to(device)
        loss = F.cross_entropy(model(x), ytr[b].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)
    sched.step()
    f1 = f1_score(yva, predict(model, Xva), average="macro")
    log.append(f"epoch {epoch + 1} loss {total / len(Xtr):.4f} val macro f1 {f1:.4f}")
    print(log[-1], flush=True)
    if f1 > best:
        best = f1
        torch.save(model.state_dict(), R + "baseline.pt")

open(R + "train_log.txt", "w").write("\n".join(log) + "\n")

# test set is used only once, with the best model on validation
model.load_state_dict(torch.load(R + "baseline.pt"))
pred = predict(model, Xte)

# mistakes where a "do not" symbol is read as something allowed
is_dn = torch.tensor([c.startswith("do_not") for c in classes])
dn_true = is_dn[yte]
dn_allowed = int((dn_true & ~is_dn[pred]).sum())

report = classification_report(yte, pred, target_names=classes, digits=3)
open(R + "classification_report.txt", "w").write(report)
print(report)
fig, ax = plt.subplots(figsize=(11, 10))
ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=classes, xticks_rotation=90, ax=ax, colorbar=False)
plt.tight_layout()
plt.savefig(R + "confusion.png", dpi=90)

# latency on cpu for one image
model = model.cpu().eval()
one = Xte[:1]
times = []
with torch.no_grad():
    for i in range(110):
        start = time.perf_counter()
        model(one)
        times.append((time.perf_counter() - start) * 1000)
size_mb = sum(t.numel() * t.element_size() for t in model.state_dict().values()) / 1e6

metrics = {
    "test_macro_f1": round(float(f1_score(yte, pred, average="macro")), 4),
    "test_accuracy": round(float(accuracy_score(yte, pred)), 4),
    "best_val_macro_f1": round(float(best), 4),
    "do_not_read_as_allowed": dn_allowed,
    "do_not_test_samples": int(dn_true.sum()),
    "parameters": params,
    "size_mb": round(size_mb, 2),
    "latency_ms_median": round(float(np.median(times[10:])), 3),
    "epochs": EPOCHS,
    "seed": SEED,
}
json.dump(metrics, open(R + "metrics.json", "w"), indent=2)
print(metrics)
