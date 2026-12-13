import random
import numpy as np
import torch
from torchvision import datasets, transforms


def set_seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def load_data():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(root="data", train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root="data", train=False, download=True, transform=tf)
    split = torch.Generator().manual_seed(42)
    train, val = torch.utils.data.random_split(full, [55000, 5000], generator=split)
    return train, val, test


def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def load_tensors():
    # whole dataset as normalized tensors, faster than using transform every time
    out = []
    for is_train in (True, False):
        d = datasets.FashionMNIST(root="data", train=is_train, download=True)
        x = (d.data.unsqueeze(1).float() / 255 - 0.2860) / 0.3530
        out += [x, d.targets]
    return out
