# cut every symbol out of the photos and split by original photo
# run from repo root, needs the Roboflow COCO export unzipped in data/carescan
import os
import glob
import json
import hashlib
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
SIZE = 64
RAW = "data/carescan/"
R = "project/results/"

groups = {
    "wash_30": ["30C"],
    "wash_40": ["40C"],
    "wash_50_plus": ["50C", "60C", "70C", "95C"],
    "machine_wash": ["machine_wash_normal", "machine_wash_delicate", "machine_wash_permanent_press"],
    "hand_wash": ["hand_wash"],
    "do_not_wash": ["DN_wash"],
    "bleach_ok": ["bleach", "chlorine_bleach", "non_chlorine_bleach"],
    "do_not_bleach": ["DN_bleach"],
    "tumble_dry": ["tumble_dry_low", "tumble_dry_medium", "tumble_dry_normal", "tumble_dry_no_heat"],
    "do_not_tumble_dry": ["DN_tumble_dry"],
    "natural_dry": ["dry_flat", "line_dry", "drip_dry", "shade_dry", "line_dry_in_shade", "natural_dry"],
    "iron_ok": ["iron", "iron_low", "iron_medium", "iron_high", "steam"],
    "do_not_iron": ["DN_iron"],
    "dry_clean": ["dry_clean", "dry_clean_any_solvent", "dry_clean_any_solvent_except_trichloroethylene",
                  "dry_clean_petrol_only", "dry_clean_short_cycle", "dry_clean_reduced_moisture",
                  "dry_clean_no_steam", "dry_clean_low_heat", "wet_clean"],
    "do_not_dry_clean": ["DN_dry_clean"],
}
# DN_dry, DN_steam, DN_wring and wring are left out
classes = list(groups)
to_group = {name: i for i, g in enumerate(classes) for name in groups[g]}

# 1. read annotations from both folders, we make our own split
photos = []
for folder in ["train", "valid"]:
    d = json.load(open(RAW + folder + "/_annotations.coco.json"))
    names = {c["id"]: c["name"] for c in d["categories"]}
    boxes = {}
    for a in d["annotations"]:
        boxes.setdefault(a["image_id"], []).append((names[a["category_id"]], a["bbox"]))
    for im in d["images"]:
        path = RAW + folder + "/" + im["file_name"]
        photos.append((path, boxes.get(im["id"], [])))
photos.sort()

# 2. photos with the same original name or the same bytes must stay in one split
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for path, _ in photos:
    original = path.split("/")[-1].split(".rf.")[0]
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    parent[find("file " + md5)] = find("name " + original)

keys = [find("name " + p.split("/")[-1].split(".rf.")[0]) for p, _ in photos]
unique = sorted(set(keys))
random.seed(SEED)
random.shuffle(unique)
n = len(unique)
split_of = {k: "train" for k in unique[:int(0.7 * n)]}
split_of.update({k: "val" for k in unique[int(0.7 * n):int(0.85 * n)]})
split_of.update({k: "test" for k in unique[int(0.85 * n):]})

# 3. crop
data = {s: ([], []) for s in ["train", "val", "test"]}
rows = []
skipped_class, skipped_small, skipped_full = 0, 0, 0
for (path, boxes), key in zip(photos, keys):
    img = Image.open(path).convert("L")
    for name, (x, y, w, h) in boxes:
        x, y, w, h = float(x), float(y), float(w), float(h)
        if name not in to_group:
            skipped_class += 1
            continue
        if w < 8 or h < 8:
            skipped_small += 1
            continue
        if w >= 600 or h >= 600:
            # broken annotation, the box covers the whole image
            skipped_full += 1
            continue
        crop = img.crop((max(x, 0), max(y, 0), min(x + w, img.width), min(y + h, img.height)))
        crop = np.array(crop.resize((SIZE, SIZE)), dtype=np.uint8)
        split = split_of[key]
        data[split][0].append(crop)
        data[split][1].append(to_group[name])
        rows.append({"split": split, "label": classes[to_group[name]], "original": name,
                     "photo": path.split("/")[-1], "group": key})

table = pd.DataFrame(rows)
assert table.groupby("group").split.nunique().max() == 1

arrays = {}
for s in data:
    arrays["x_" + s] = np.stack(data[s][0])
    arrays["y_" + s] = np.array(data[s][1])
held = [p for (p, _), k in zip(photos, keys) if split_of[k] != "train"]
json.dump(held, open(R + "held_out_photos.json", "w"), indent=1)
np.savez_compressed("data/carescan.npz", classes=np.array(classes), **arrays)

counts = pd.crosstab(table.label, table.split)[["train", "val", "test"]].loc[classes]
counts.to_csv(R + "class_counts.csv")

# 50 random crops to check the labels by hand
all_x = np.concatenate([arrays["x_train"], arrays["x_val"], arrays["x_test"]])
all_y = np.concatenate([arrays["y_train"], arrays["y_val"], arrays["y_test"]])
pick = random.sample(range(len(all_x)), 50)
fig, axes = plt.subplots(10, 5, figsize=(10, 22))
for k, (ax, i) in enumerate(zip(axes.flat, pick)):
    ax.imshow(all_x[i], cmap="gray")
    ax.set_title(f"{k + 1}. {classes[all_y[i]]}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
if not os.path.exists(R + "label_check.png"):
    # keep the sheet that was already checked by hand
    plt.savefig(R + "label_check.png", dpi=80)

report = [f"photos: {len(photos)}", f"original photo groups: {n}", f"crops used: {len(table)}",
          f"crops in left out classes: {skipped_class}", f"boxes smaller than 8 px: {skipped_small}",
          f"broken boxes covering the whole image: {skipped_full}",
          "groups shared between splits: 0"]
open(R + "validation_report.txt", "w").write("\n".join(report) + "\n")
print("\n".join(report))
print(counts)
