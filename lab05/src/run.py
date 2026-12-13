import random
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

from engine import Value

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_default_dtype(torch.float64)
out = []


def log(text):
    print(text)
    out.append(text)


def f(a, b, c):
    return ((a * b + c) ** 2).relu().sum()


# check gradients of ((a*b + c)**2).relu().sum()
vals = [np.random.randn(3) for _ in range(3)]
mine = [[Value(v) for v in arr] for arr in vals]
total = Value(0.0)
for a, b, c in zip(*mine):
    total = total + ((a * b + c) ** 2).relu()
total.backward()
tensors = [torch.tensor(v, requires_grad=True) for v in vals]
f(*tensors).backward()
diff_torch = max(abs(mine[i][j].grad - tensors[i].grad[j].item()) for i in range(3) for j in range(3))
diff_num = 0
for i in range(3):
    for j in range(3):
        plus = [v.copy() for v in vals]
        minus = [v.copy() for v in vals]
        plus[i][j] += 1e-6
        minus[i][j] -= 1e-6
        num = (f(*map(torch.tensor, plus)) - f(*map(torch.tensor, minus))).item() / 2e-6
        diff_num = max(diff_num, abs(num - mine[i][j].grad))
log(f"max diff vs autograd: {diff_torch:.2e}")
log(f"max diff vs numerical: {diff_num:.2e}")

# tiny model 2 -> 8 -> 1 on two moons
X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
EPOCHS = 30
LR = 0.5


def train_mine():
    random.seed(42)
    w1 = [[Value(random.uniform(-1, 1)) for _ in range(2)] for _ in range(8)]
    b1 = [Value(0.0) for _ in range(8)]
    w2 = [Value(random.uniform(-1, 1)) for _ in range(8)]
    b2 = Value(0.0)
    params = [w for row in w1 for w in row] + b1 + w2 + [b2]
    Xb, yb = X[:200], y[:200]
    for epoch in range(EPOCHS):
        loss = Value(0.0)
        correct = 0
        for x, t in zip(Xb, yb):
            h = [(w1[k][0] * x[0] + w1[k][1] * x[1] + b1[k]).relu() for k in range(8)]
            z = b2
            for k in range(8):
                z = z + w2[k] * h[k]
            p = z.sigmoid()
            if t == 1:
                loss = loss + p.log() * -1
            else:
                loss = loss + (p * -1 + 1).log() * -1
            correct += (p.data > 0.5) == t
        loss = loss * (1 / len(Xb))
        for q in params:
            q.grad = 0.0
        loss.backward()
        for q in params:
            q.data -= LR * q.grad
    return loss.data, correct / len(Xb)


def train_torch():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    Xt = torch.tensor(X[:200])
    yt = torch.tensor(y[:200], dtype=torch.float64).unsqueeze(1)
    for epoch in range(EPOCHS):
        opt.zero_grad()
        p = model(Xt)
        loss = nn.functional.binary_cross_entropy(p, yt)
        loss.backward()
        opt.step()
    return loss.item(), ((p > 0.5) == yt).double().mean().item()


for name, fn in [("my engine", train_mine), ("pytorch", train_torch)]:
    fn()
    times = []
    for i in range(5):
        start = time.perf_counter()
        loss, acc = fn()
        times.append(time.perf_counter() - start)
    log(f"{name}: loss {loss:.4f} acc {acc:.4f} median time {np.median(times):.4f} s")

# eager vs compiled
torch.set_default_dtype(torch.float32)
model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10)).eval()
x = torch.randn(32, 64)


def median_ms(fn, n=200):
    with torch.no_grad():
        for i in range(10):
            fn()
        times = []
        for i in range(n):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
    return np.median(times) * 1000


traced = torch.jit.trace(model, x)
log(str(traced.graph))
log(f"eager {median_ms(lambda: model(x)):.4f} ms")
log(f"traced {median_ms(lambda: traced(x)):.4f} ms")
try:
    compiled = torch.compile(model)
    log(f"compiled {median_ms(lambda: compiled(x)):.4f} ms")
except Exception as e:
    log(f"torch.compile not supported here: {type(e).__name__}")

a = torch.randn(2000, 2000)
view = a.t()
cont = view.contiguous()
for name, t in [("a", a), ("a.t()", view), ("a.t().contiguous()", cont)]:
    log(f"{name}: shape {tuple(t.shape)} dtype {t.dtype} contiguous {t.is_contiguous()} "
        f"sum-of-rows {median_ms(lambda: t.sum(dim=1), 30):.3f} ms, add {median_ms(lambda: t + 1, 30):.3f} ms")
open("lab05/results/output.txt", "w").write("\n".join(out) + "\n")
