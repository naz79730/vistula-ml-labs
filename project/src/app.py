# prototype service for CareScan
# run from repo root: uvicorn app:app --app-dir project/src
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from torchvision.models import mobilenet_v3_small

CLASSES = ["wash_30", "wash_40", "wash_50_plus", "machine_wash", "hand_wash", "do_not_wash", "bleach_ok",
           "do_not_bleach", "tumble_dry", "do_not_tumble_dry", "natural_dry", "iron_ok", "do_not_iron",
           "dry_clean", "do_not_dry_clean"]


class Net(nn.Module):
    # same as in train_pretrained.py
    def __init__(self):
        super().__init__()
        self.base = mobilenet_v3_small()
        self.base.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, len(CLASSES)))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=96, mode="bilinear", align_corners=False)
        return self.base((x.repeat(1, 3, 1, 1) - self.mean) / self.std)


model = Net()
model.load_state_dict(torch.load("project/results/pretrained/model.pt"))
model.eval()
app = FastAPI()


class Item(BaseModel):
    image: list  # 64x64 grayscale crop of one symbol, values 0-1


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Item):
    try:
        x = np.array(item.image, dtype=np.float32)
    except (ValueError, TypeError):
        raise HTTPException(400, "image must be a 64x64 list of numbers")
    if x.shape != (64, 64) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise HTTPException(400, "image must be 64x64 with values between 0 and 1")
    with torch.no_grad():
        p = model(torch.from_numpy(x).view(1, 1, 64, 64)).softmax(1)[0]
    return {"symbol": CLASSES[int(p.argmax())], "confidence": round(float(p.max()), 4)}
