import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity

from data import set_seed, load_data
from models import CNN
from train import load_config, train

R = "lab06/results/"


def profile_epoch(train_set):
    set_seed()
    model = CNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True)
    parts = ["data_loading", "forward", "backward", "optimizer"]
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        it = iter(loader)
        while True:
            with record_function("data_loading"):
                batch = next(it, None)
            if batch is None:
                break
            x, y = batch
            with record_function("forward"):
                loss = nn.functional.cross_entropy(model(x), y)
            with record_function("backward"):
                opt.zero_grad()
                loss.backward()
            with record_function("optimizer"):
                opt.step()
    times = {e.key: e.cpu_time_total for e in prof.key_averages() if e.key in parts}
    total = sum(times.values())
    df = pd.DataFrame([{"part": p, "seconds": times[p] / 1e6, "percent": 100 * times[p] / total} for p in parts])
    df.to_csv(R + "profile.csv", index=False)
    print(df)


if __name__ == "__main__":
    set_seed()
    train_set, val_set, test_set = load_data()
    profile_epoch(train_set)

    rows = []
    for w in [0, 1, 2, 4, 8]:
        loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True, num_workers=w)
        start = time.perf_counter()
        for batch in loader:
            pass
        load_only = time.perf_counter() - start
        r = train(load_config(num_workers=w, epochs=1), f"workers{w}", train_set, val_set)
        rows.append({"num_workers": w, "load_only_s": load_only, "train_samples_per_s": r["throughput"]})
    df = pd.DataFrame(rows)
    df.to_csv(R + "workers.csv", index=False)
    print(df)
    plt.figure()
    plt.plot(df.num_workers, df.train_samples_per_s, marker="o")
    plt.xlabel("num_workers")
    plt.ylabel("samples / s")
    plt.savefig(R + "workers.png")

    rows = []
    for bs in [32, 64, 128, 256, 512]:
        r = train(load_config(batch_size=bs), f"batch{bs}", train_set, val_set)
        rows.append({"batch_size": bs, "samples_per_s": r["throughput"], "peak_rss_mb": r["peak_mb"], "val_acc": r["val_acc"]})
    pd.DataFrame(rows).to_csv(R + "batch_size.csv", index=False)

    rows = []
    for opt, lr in [("adam", 0.001), ("sgd", 0.01)]:
        for sched in ["step", "cosine", "plateau"]:
            r = train(load_config(optimizer=opt, lr=lr, scheduler=sched, epochs=10), f"{opt}_{sched}", train_set, val_set)
            rows.append({"optimizer": opt, "scheduler": sched, "val_acc": r["val_acc"], "loss": r["history"][-1]["loss"]})
    pd.DataFrame(rows).to_csv(R + "schedulers.csv", index=False)

    big = train(load_config(batch_size=256), "batch256", train_set, val_set)
    acc = train(load_config(batch_size=64, accum_steps=4), "batch64x4", train_set, val_set)
    pd.DataFrame([{"epoch": a["epoch"], "loss_256": a["loss"], "val_256": a["val_acc"], "loss_64x4": b["loss"], "val_64x4": b["val_acc"]}
                  for a, b in zip(big["history"], acc["history"])]).to_csv(R + "accumulation.csv", index=False)

    full = train(load_config(), "full", train_set, val_set)
    train(load_config(), "stopped_at_3", train_set, val_set, stop_at=3)
    resumed = train(load_config(), "resumed", train_set, val_set, resume=True)
    df = pd.DataFrame([{"epoch": a["epoch"], "loss_full": a["loss"], "loss_resumed": b["loss"], "val_full": a["val_acc"], "val_resumed": b["val_acc"]}
                       for a, b in zip(full["history"], resumed["history"])])
    df.to_csv(R + "resume.csv", index=False)
    plt.figure()
    plt.plot(df.epoch, df.loss_full, marker="o", label="no interrupt")
    plt.plot(df.epoch, df.loss_resumed, linestyle="--", marker="x", label="resumed at epoch 3")
    plt.xlabel("epoch")
    plt.ylabel("train loss")
    plt.legend()
    plt.savefig(R + "resume.png")
    print("LAB6 DONE")
