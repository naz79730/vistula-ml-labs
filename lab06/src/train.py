import os
import time
import mlflow
import psutil
import torch
import torch.nn as nn
import yaml

from data import set_seed, load_data, accuracy
from models import CNN


def load_config(**changes):
    cfg = yaml.safe_load(open("lab06/src/config.yaml"))
    cfg.update(changes)
    return cfg


def train(cfg, name, train_set, val_set, stop_at=None, resume=False):
    set_seed()
    model = CNN()
    if cfg["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    sched = None
    if cfg["scheduler"] == "step":
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.3)
    elif cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    elif cfg["scheduler"] == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=1)

    shuffle = torch.Generator().manual_seed(cfg["seed"])
    loader = torch.utils.data.DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True,
                                         num_workers=cfg["num_workers"], generator=shuffle)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=512)

    start_epoch = 0
    history = []
    if resume:
        ck = torch.load(cfg["checkpoint"])
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        shuffle.set_state(ck["rng"])
        start_epoch, history = ck["epoch"], ck["history"]

    peak = 0
    samples = 0
    began = time.perf_counter()
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=name):
        mlflow.log_params(cfg)
        for epoch in range(start_epoch, cfg["epochs"]):
            model.train()
            total = 0
            opt.zero_grad()
            for step, (x, y) in enumerate(loader):
                loss = nn.functional.cross_entropy(model(x), y)
                (loss / cfg["accum_steps"]).backward()
                if (step + 1) % cfg["accum_steps"] == 0 or step + 1 == len(loader):
                    opt.step()
                    opt.zero_grad()
                total += loss.item() * len(y)
                samples += len(y)
                if step % 50 == 0:
                    peak = max(peak, psutil.Process().memory_info().rss)
            val_acc = accuracy(model, val_loader)
            if cfg["scheduler"] == "plateau":
                sched.step(1 - val_acc)
            elif sched:
                sched.step()
            history.append({"epoch": epoch + 1, "loss": total / len(train_set), "val_acc": val_acc})
            mlflow.log_metric("loss", history[-1]["loss"], step=epoch + 1)
            mlflow.log_metric("val_acc", val_acc, step=epoch + 1)
            print(name, history[-1], flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": shuffle.get_state(),
                        "epoch": epoch + 1, "history": history}, cfg["checkpoint"])
            if stop_at == epoch + 1:
                break
        seconds = time.perf_counter() - began
        mlflow.log_artifact("lab06/src/config.yaml")
        mlflow.log_artifact(cfg["checkpoint"])
    return {"history": history, "val_acc": history[-1]["val_acc"], "throughput": samples / seconds,
            "peak_mb": peak / 1024 / 1024, "model": model}
