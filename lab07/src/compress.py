import copy
import io
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from codecarbon import OfflineEmissionsTracker
from thop import profile

from data import set_seed, load_tensors
from nets import make_cnn, teacher, student

R = "lab07/results/"
set_seed()
Xtr, ytr, Xte, yte = load_tensors()


def train(model, epochs, masks=None, teach=None, T=4, alpha=0.5):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            idx = order[i:i + 128]
            out = model(Xtr[idx])
            loss = F.cross_entropy(out, ytr[idx])
            if teach is not None:
                with torch.no_grad():
                    t_out = teach(Xtr[idx])
                kd = F.kl_div(F.log_softmax(out / T, 1), F.softmax(t_out / T, 1), reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * T * T * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            if masks:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in masks:
                            p *= masks[name]
        print("epoch", epoch + 1, flush=True)
    return model


def evaluate(model):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(Xte[i:i + 1000]).argmax(1) for i in range(0, len(Xte), 1000)])
    return (pred == yte).float().mean().item()


def latency(model):
    model.eval()
    x = Xte[:1]
    times = []
    with torch.no_grad():
        model(x)
        for i in range(100):
            start = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - start)
    return np.median(times) * 1000


def size_kb(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.tell() / 1024


def sparse_size_kb(model):
    # store only non zero values + their int32 position
    out = {}
    for k, v in model.state_dict().items():
        if "weight" in k:
            flat = v.flatten()
            idx = flat.nonzero().flatten()
            out[k] = (idx.int(), flat[idx].clone())
        else:
            out[k] = v
    return size_kb(out)


def make_masks(model, sparsity, per_layer):
    weights = {n: p for n, p in model.named_parameters() if "weight" in n}
    if not per_layer:
        all_w = torch.cat([p.detach().abs().flatten() for p in weights.values()])
        limit = all_w.kthvalue(max(1, int(sparsity * len(all_w)))).values
    masks = {}
    for n, p in weights.items():
        if per_layer:
            flat = p.detach().abs().flatten()
            limit = flat.kthvalue(max(1, int(sparsity * len(flat)))).values
        masks[n] = (p.detach().abs() > limit).float() if sparsity > 0 else torch.ones_like(p)
    return masks


def structured(model, amount):
    # remove whole conv filters with the smallest L2 norm
    keep = []
    for layer in (model[0], model[3]):
        norms = layer.weight.detach().flatten(1).norm(dim=1)
        n = int(round(len(norms) * (1 - amount)))
        keep.append(norms.topk(n).indices.sort().values)
    k1, k2 = keep
    new = make_cnn(len(k1), len(k2), model[7].out_features)
    with torch.no_grad():
        new[0].weight.copy_(model[0].weight[k1])
        new[0].bias.copy_(model[0].bias[k1])
        new[3].weight.copy_(model[3].weight[k2][:, k1])
        new[3].bias.copy_(model[3].bias[k2])
        cols = torch.cat([torch.arange(i * 49, (i + 1) * 49) for i in k2.tolist()])
        new[7].weight.copy_(model[7].weight[:, cols])
        new[7].bias.copy_(model[7].bias)
        new[9].load_state_dict(model[9].state_dict())
    return new


def energy(model):
    tracker = OfflineEmissionsTracker(country_iso_code="POL", log_level="error", save_to_file=False)
    tracker.start()
    for i in range(20):
        evaluate(model)
    tracker.stop()
    data = tracker.final_emissions_data
    return data.energy_consumed * 3600000 / 200000 * 1000  # mJ per image


def info(name, model):
    params = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    macs, _ = profile(copy.deepcopy(model), inputs=(Xte[:1],), verbose=False)
    return {"model": name, "accuracy": evaluate(model), "params": params, "nonzero_params": nonzero,
            "size_kb": size_kb(model.state_dict()), "latency_ms": latency(model), "macs": int(macs)}


def main():
    base = train(teacher(), 5)
    torch.save(base.state_dict(), R + "teacher.pt")

    rows = []
    for per_layer in [False, True]:
        for s in [0, 0.25, 0.5, 0.75, 0.9, 0.95]:
            set_seed()
            model = copy.deepcopy(base)
            masks = make_masks(model, s, per_layer)
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in masks:
                        p *= masks[n]
            train(model, 3, masks=masks)
            kind = "per_layer" if per_layer else "global"
            rows.append({"type": kind, "sparsity": s, "accuracy": evaluate(model), "latency_ms": latency(model),
                         "dense_kb": size_kb(model.state_dict()), "sparse_kb": sparse_size_kb(model)})
            print(rows[-1], flush=True)
            if kind == "global" and s == 0.9:
                torch.save(model.state_dict(), R + "pruned90.pt")
    for a in [0.1, 0.25, 0.5]:
        set_seed()
        model = train(structured(base, a), 3)
        rows.append({"type": "structured", "sparsity": a, "accuracy": evaluate(model), "latency_ms": latency(model),
                     "dense_kb": size_kb(model.state_dict()), "sparse_kb": None})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(R + "pruning.csv", index=False)
    plt.figure()
    for kind, part in df.groupby("type"):
        plt.plot(part.sparsity, part.accuracy, marker="o", label=kind)
    plt.xlabel("sparsity (filters removed for structured)")
    plt.ylabel("test accuracy")
    plt.legend()
    plt.savefig(R + "sparsity_curve.png")

    set_seed()
    plain = train(student(), 5)
    set_seed()
    kd = train(student(), 5, teach=base.eval())
    torch.save(plain.state_dict(), R + "student_plain.pt")
    torch.save(kd.state_dict(), R + "student_kd.pt")
    pruned = teacher()
    pruned.load_state_dict(torch.load(R + "pruned90.pt"))
    summary = []
    for name, m in [("baseline", base), ("pruned_90", pruned), ("student_plain", plain), ("student_distilled", kd)]:
        row = info(name, m)
        row["train_images"] = len(Xtr)
        row["energy_mj_per_image"] = energy(m)
        summary.append(row)
    pd.DataFrame(summary).to_csv(R + "summary.csv", index=False)
    print(pd.DataFrame(summary).T)
    print("LAB7 DONE")


if __name__ == "__main__":
    main()
