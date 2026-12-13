# crops from the extra Roboflow data sets, used only for training
# run prepare.py first
import glob
import json
import numpy as np
import pandas as pd
from PIL import Image

SIZE = 64
R = "project/results/"
classes = [str(c) for c in np.load("data/carescan.npz")["classes"]]

# same groups as prepare.py, plus the class names of the other data sets
source = open("project/src/prepare.py").read()
start = source.index("groups = {")
exec(source[start:source.index("# DN_dry, DN_steam")])
to_group = {name: g for g in groups for name in groups[g]}
more = {
    "wash_30": ["30_deg", "regular-machine-wash-30", "gentle-machine-wash-30", "especially-gentle-machine-wash-30"],
    "wash_40": ["40_deg", "regular-machine-wash-40", "gentle-machine-wash-40", "especially-gentle-machine-wash-40"],
    "wash_50_plus": ["50_deg", "60_deg", "90C"],
    "hand_wash": ["hand-wash-only"],
    "do_not_wash": ["washing-prohibited"],
    "bleach_ok": ["bleaching", "do-not-bleach-with-chlorine", "whitening-allowed"],
    "do_not_bleach": ["DN_bleah", "whitening-prohibited"],
    "tumble_dry": ["tumbe_dry", "tumbe_dry_1", "tumbe_dry_2", "tumble_dry_high", "tumble_dry_delicate",
                   "tumble_dry_very_delicate", "drying-at-low-temperatures",
                   "delicate-drying-at-low-temperatures"],
    "do_not_tumble_dry": ["DN_tumbe_dry", "tumble-drying-is-prohibited"],
    "natural_dry": ["dry_shade", "dry_flat_in_shade", "drip_dry_in_shade", "drying-in-a-horizontal-position",
                    "drying-without-pre-spinning", "vertical-drying"],
    "iron_ok": ["iron_1", "iron_2", "iron_3", "Ironing-at-low-temperatures", "ironing-at-medium-temperatures"],
    "do_not_iron": ["ironing-is-prohibited"],
    "dry_clean": ["clean_PCE", "clean_PCE_1", "wet_clean_delicate", "wet_clean_very_delicate",
                  "dry_clean_petrol_only_delicate", "dry_clean_petrol_only_very_delicate",
                  "dry_clean_any_solvent_except_trichloroethylene_delicate",
                  "dry_clean_any_solvent_except_trichloroethylene_very_delicate",
                  "dry-cleaning-with-special-reagents", "gentle-dry-cleaning-with-special-reagents"],
    "do_not_dry_clean": ["DN_clean", "dry-cleaning-not-allowed"],
}
for g in more:
    for name in more[g]:
        to_group[name] = g


def original_name(path):
    return path.split("/")[-1].split(".rf.")[0]


def small(path):
    x = np.array(Image.open(path).convert("L").resize((64, 64)), dtype=np.float32).ravel()
    x = x - x.mean()
    return x / (np.linalg.norm(x) + 1e-6)


# every name that is already in CareScan is skipped
used = {original_name(p) for p in glob.glob("data/carescan/*/*.jpg")}
# pictures of the validation and test photos, to also catch copies with another name
photos = json.load(open(R + "held_out_photos.json"))
held = np.stack([small(p) for p in photos])

X, Y, S, rows = [], [], [], []
# the order matters: a name is taken only from the first set that has it
for name in ["carelable", "coach", "carelabels3", "formula", "washing"]:
    new_names, same_name, same_picture, crops = set(), 0, 0, 0
    for ann in sorted(glob.glob(f"data/extra/{name}/*/_annotations.coco.json")):
        folder = ann.rsplit("/", 1)[0]
        d = json.load(open(ann))
        labels = {c["id"]: c["name"] for c in d["categories"]}
        boxes = {}
        for a in d["annotations"]:
            boxes.setdefault(a["image_id"], []).append((labels[a["category_id"]], a["bbox"]))
        for im in sorted(d["images"], key=lambda i: i["file_name"]):
            path = folder + "/" + im["file_name"]
            if original_name(path) in used:
                same_name += 1
                continue
            if (held @ small(path)).max() > 0.9:
                same_picture += 1
                continue
            new_names.add(original_name(path))
            img = Image.open(path).convert("L")
            for label, box in boxes.get(im["id"], []):
                x, y, w, h = map(float, box)
                if label not in to_group or w < 8 or h < 8 or w >= 0.93 * img.width or h >= 0.93 * img.height:
                    continue
                crop = img.crop((max(x, 0), max(y, 0), min(x + w, img.width), min(y + h, img.height)))
                X.append(np.array(crop.resize((SIZE, SIZE)), dtype=np.uint8))
                Y.append(classes.index(to_group[label]))
                S.append(name)
                crops += 1
    used |= new_names
    rows.append({"dataset": name, "new_originals": len(new_names), "crops": crops,
                 "images_skipped_same_name": same_name, "images_skipped_same_picture": same_picture})

np.savez_compressed("data/extra.npz", x=np.stack(X), y=np.array(Y), source=np.array(S))
pd.DataFrame(rows).to_csv(R + "extra_data.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
