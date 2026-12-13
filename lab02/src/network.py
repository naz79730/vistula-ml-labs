import random
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)


def init(width):
    sizes = [(64, width), (width, width), (width, 10)]
    W = [np.random.normal(0, 0.1, s) for s in sizes]  # variance 0.01
    b = [np.zeros(s[1]) for s in sizes]
    return W, b


def relu(z):
    return np.maximum(z, 0)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(X, W, b):
    z1 = X @ W[0] + b[0]
    a1 = relu(z1)
    z2 = a1 @ W[1] + b[1]
    a2 = relu(z2)
    out = softmax(a2 @ W[2] + b[2])
    return z1, a1, z2, a2, out


def loss_fn(out, Y):
    return -np.mean(np.sum(Y * np.log(out + 1e-12), axis=1))


def backward(X, Y, W, cache):
    z1, a1, z2, a2, out = cache
    d3 = (out - Y) / len(X)
    d2 = (d3 @ W[2].T) * (z2 > 0)
    d1 = (d2 @ W[1].T) * (z1 > 0)
    gW = [X.T @ d1, a1.T @ d2, a2.T @ d3]
    gb = [d1.sum(axis=0), d2.sum(axis=0), d3.sum(axis=0)]
    return gW, gb


def grad_check(X, Y):
    W, b = init(16)
    gW, gb = backward(X, Y, W, forward(X, W, b))
    passed = 0
    lines = []
    for i in range(10):
        layer = i % 3
        # pick a weight with non zero gradient
        nonzero = np.argwhere(np.abs(gW[layer]) > 1e-5)
        r, c = nonzero[np.random.randint(len(nonzero))]
        old = W[layer][r, c]
        W[layer][r, c] = old + 1e-5
        plus = loss_fn(forward(X, W, b)[-1], Y)
        W[layer][r, c] = old - 1e-5
        minus = loss_fn(forward(X, W, b)[-1], Y)
        W[layer][r, c] = old
        numeric = (plus - minus) / 2e-5
        analytic = gW[layer][r, c]
        error = abs(numeric - analytic) / (abs(numeric) + abs(analytic))
        passed += error < 1e-6
        lines.append(f"layer {layer+1} [{r},{c}] analytic={analytic:.8e} numeric={numeric:.8e} error={error:.2e}")
    lines.append(f"passed {passed}/10")
    return "\n".join(lines)


X, y = load_digits(return_X_y=True)
X = X / 16
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)
Y_train = np.eye(10)[y_train]

W, b = init(64)
out = forward(X_train, W, b)[-1]
assert out.shape == (len(X_train), 10)
assert np.all(np.abs(out.sum(axis=1) - 1) < 1e-6)
print("untrained loss", loss_fn(out, Y_train))

check = grad_check(X_train[:32], Y_train[:32])
print(check)
open("lab02/results/grad_check.txt", "w").write(f"untrained loss {loss_fn(out, Y_train):.4f}\n{check}\n")

rows = ["width,lr,final_loss,test_accuracy"]
plt.figure(figsize=(9, 6))
for width in [16, 64]:
    for lr in [0.001, 0.01, 0.1]:
        np.random.seed(42)
        W, b = init(width)
        history = []
        for epoch in range(50):
            order = np.random.permutation(len(X_train))
            for i in range(0, len(X_train), 32):
                idx = order[i:i + 32]
                gW, gb = backward(X_train[idx], Y_train[idx], W, forward(X_train[idx], W, b))
                for k in range(3):
                    W[k] -= lr * gW[k]
                    b[k] -= lr * gb[k]
            history.append(loss_fn(forward(X_train, W, b)[-1], Y_train))
            print(f"width {width} lr {lr} epoch {epoch+1} loss {history[-1]:.4f}")
        acc = np.mean(forward(X_test, W, b)[-1].argmax(axis=1) == y_test)
        rows.append(f"{width},{lr},{history[-1]:.4f},{acc:.4f}")
        plt.plot(history, label=f"W={width} lr={lr}")
plt.xlabel("epoch")
plt.ylabel("train loss")
plt.legend()
plt.savefig("lab02/results/loss_curves.png")
open("lab02/results/accuracy.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

# timing
timing = ["width,forward_ms,backward_ms"]
for width in [16, 64]:
    W, b = init(width)
    xb, yb = X_train[:32], Y_train[:32]
    cache = forward(xb, W, b)
    f_times, b_times = [], []
    for i in range(101):
        t0 = time.perf_counter()
        forward(xb, W, b)
        t1 = time.perf_counter()
        backward(xb, yb, W, cache)
        t2 = time.perf_counter()
        f_times.append(t1 - t0)
        b_times.append(t2 - t1)
    timing.append(f"{width},{np.median(f_times[1:])*1000:.5f},{np.median(b_times[1:])*1000:.5f}")
open("lab02/results/timing.csv", "w").write("\n".join(timing) + "\n")
print("\n".join(timing))
