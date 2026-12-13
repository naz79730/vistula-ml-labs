# sends 500 normal test images and then 500 shifted ones to the running server
import numpy as np
import requests
from torchvision import datasets

from preprocess import normalize, HIGH

URL = "http://127.0.0.1:8765/predict"
test = datasets.FashionMNIST(root="data", train=False, download=True)
rng = np.random.default_rng(42)
pick = rng.choice(len(test.data), 1000, replace=False)
x = normalize(test.data[pick].numpy())[:, 0]
y = test.targets[pick].numpy()

lines = []
for name, part, labels in [("normal", x[:500], y[:500]),
                           ("shifted +0.5", np.minimum(x[500:] + 0.5, HIGH - 0.01), y[500:])]:
    correct = 0
    for image, label in zip(part, labels):
        r = requests.post(URL, json={"image": image.tolist()})
        r.raise_for_status()
        correct += r.json()["prediction"] == label
    lines.append(f"{name}: accuracy {correct / len(part):.3f}")
print("\n".join(lines))
open("lab10/results/simulate.txt", "w").write("\n".join(lines) + "\n")
