import hashlib
import random
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

random.seed(42)
np.random.seed(42)

INT_COLS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
RANGES = {"age": (17, 90), "hours-per-week": (1, 99), "capital-gain": (0, 99999), "capital-loss": (0, 4356)}


def ingest():
    data = fetch_openml(name="adult", version=2, as_frame=True, data_home="data")
    df = data.frame
    print("rows", df.shape[0], "columns", df.shape[1])
    return df


def validate(df):
    lines = [f"rows {len(df)}, columns {df.shape[1]}"]
    target = df.columns[-1]
    for col in df.columns:
        if col in INT_COLS:
            ok = pd.api.types.is_integer_dtype(df[col])
        else:
            ok = str(df[col].dtype) == "category"
        missing = int((df[col].isna() | (df[col].astype(str) == "?")).sum())
        lines.append(f"{col}: type {df[col].dtype} ok={ok} missing={missing}")
    for col, (low, high) in RANGES.items():
        bad = int((~df[col].between(low, high)).sum())
        lines.append(f"range {col} [{low},{high}]: {bad} violations")
    lines.append(f"exact duplicate rows: {int(df.duplicated().sum())}")
    features = [c for c in df.columns if c != target]
    groups = df.astype(str).groupby(features)[target].nunique()
    lines.append(f"duplicate feature groups with conflicting labels: {int((groups > 1).sum())}")
    sample = df.sample(50, random_state=42)
    impossible = 0
    for col, (low, high) in RANGES.items():
        impossible += int((~sample[col].between(low, high)).sum())
    impossible += int((~sample["education-num"].between(1, 16)).sum())
    lines.append(f"50 random rows, impossible values: {impossible}")
    sample.to_csv("lab04/results/sample50.csv", index=False)
    return "\n".join(lines)


def add_features(X):
    X = X.copy()
    X["capital_net"] = X["capital-gain"] - X["capital-loss"]
    X["hours_per_age"] = X["hours-per-week"] / (X["age"] - 16)
    return X


def prepare(train, test, use_new):
    target = train.columns[-1]
    X_train, X_test = train.drop(columns=target), test.drop(columns=target)
    y_train = (train[target].astype(str).str.contains(">")).astype(int)
    y_test = (test[target].astype(str).str.contains(">")).astype(int)
    X_train = X_train.astype({c: object for c in X_train.columns if c not in INT_COLS})
    X_test = X_test.astype({c: object for c in X_test.columns if c not in INT_COLS})
    X_train = X_train.replace("?", np.nan)
    X_test = X_test.replace("?", np.nan)

    num = list(INT_COLS)
    cat = [c for c in X_train.columns if c not in num]

    # clip limits come from train only
    low = X_train[num].quantile(0.01)
    high = X_train[num].quantile(0.99)
    # capital columns are mostly zero, clipping is still from train
    for X in (X_train, X_test):
        X[num] = X[num].clip(low, high, axis=1)

    if use_new:
        X_train, X_test = add_features(X_train), add_features(X_test)
        num = num + ["capital_net", "hours_per_age"]

    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    A_train = pre.fit_transform(X_train)
    A_test = pre.transform(X_test)
    return A_train, A_test, y_train.values, y_test.values, pre, low, high


df = ingest()
report = validate(df)
print(report)
open("lab04/results/validation_report.txt", "w").write(report + "\n")

train, test = train_test_split(df, test_size=0.3, stratify=df[df.columns[-1]], random_state=42)
before = len(train)
train = train.drop_duplicates()
print("duplicates removed from train:", before - len(train))

rows = ["features,accuracy,f1"]
for use_new in [False, True]:
    A_train, A_test, y_train, y_test, pre, low, high = prepare(train, test, use_new)
    model = LogisticRegression(max_iter=1000, random_state=42).fit(A_train, y_train)
    pred = model.predict(A_test)
    name = "with_derived" if use_new else "original"
    rows.append(f"{name},{accuracy_score(y_test, pred):.4f},{f1_score(y_test, pred):.4f}")

joblib.dump(pre, "lab04/results/preprocessor.joblib")
h = hashlib.sha256()
for part in (A_train, y_train, A_test, y_test):
    h.update(np.ascontiguousarray(part).tobytes())
config = {
    "dataset": "adult (OpenML 1590), version 2",
    "seed": 42,
    "test_size": 0.3,
    "clip_quantiles": [0.01, 0.99],
    "derived_features": ["capital_net", "hours_per_age"],
    "duplicates_removed_from_train": before - len(train),
    "train_shape": list(A_train.shape),
    "test_shape": list(A_test.shape),
    "sha256": h.hexdigest(),
}
yaml.safe_dump(config, open("lab04/results/config.yaml", "w"), sort_keys=False)
open("lab04/results/metrics.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
print("sha256", h.hexdigest())
