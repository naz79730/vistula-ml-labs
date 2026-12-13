import os
import random
import time
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

random.seed(42)
np.random.seed(42)

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

models = {
    "logreg": LogisticRegression(max_iter=1000, random_state=42),
    "forest": RandomForestClassifier(n_estimators=100, random_state=42),
}


def memory_mb():
    return psutil.Process().memory_info().rss / 1024 / 1024


results = []
for name, model in models.items():
    model.fit(X_train, y_train)  # warm up
    train_times = []
    for i in range(5):
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_times.append(time.perf_counter() - start)
    mem_train = memory_mb()

    one = X_test[:1]
    model.predict(one)
    infer_times = []
    for i in range(100):
        start = time.perf_counter()
        model.predict(one)
        infer_times.append(time.perf_counter() - start)
    mem_infer = memory_mb()

    path = "lab01/results/model_" + name + ".joblib"
    joblib.dump(model, path)
    size = os.path.getsize(path)

    results.append({
        "model": name,
        "accuracy": round(model.score(X_test, y_test), 4),
        "train_ms": np.median(train_times) * 1000,
        "infer_ms": np.median(infer_times) * 1000,
        "size_bytes": size,
        "size_kb": size / 1024,
        "rss_train_mb": mem_train,
        "rss_infer_mb": mem_infer,
    })

df = pd.DataFrame(results)
df.to_csv("lab01/results/baseline_accuracy.csv", index=False)
print(df.T)
