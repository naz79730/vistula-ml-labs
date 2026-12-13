# compares the mean pixel value of recent requests with the training images
import json
import sys
import numpy as np
from scipy.stats import ks_2samp
from torchvision import datasets

from preprocess import normalize


def psi(reference, recent, bins=10):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(reference, edges)[0] / len(reference) + 1e-4
    q = np.histogram(recent, edges)[0] / len(recent) + 1e-4
    return float(np.sum((q - p) * np.log(q / p)))


def training_reference():
    train = datasets.FashionMNIST(root="data", train=True, download=True)
    return normalize(train.data.numpy()).mean(axis=(1, 2, 3))


def check(reference, recent):
    p_value = float(ks_2samp(reference, recent).pvalue)
    value = psi(reference, recent)
    return p_value, value, p_value < 0.01 or value > 0.2


def should_retrain(daily_alerts, accuracy_drop):
    # daily_alerts: one True/False per day, newest last
    three_days = len(daily_alerts) >= 3 and all(daily_alerts[-3:])
    return three_days or accuracy_drop > 0.05


if __name__ == "__main__":
    log = sys.argv[1] if len(sys.argv) > 1 else "lab10/logs/requests.jsonl"
    rows = [json.loads(line) for line in open(log)]
    reference = training_reference()
    window = 500
    out = []
    for i in range(0, len(rows) - window + 1, window):
        part = rows[i:i + window]
        p_value, value, alert = check(reference, np.array([r["input_mean"] for r in part]))
        out.append(f"requests {i + 1}-{i + window} ({part[0]['time']} to {part[-1]['time']}): "
                   f"KS p={p_value:.2e} PSI={value:.3f} -> {'ALERT: drift' if alert else 'ok'}")
    print("\n".join(out))
    open("lab10/results/drift.txt", "w").write("\n".join(out) + "\n")
