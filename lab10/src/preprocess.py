import hashlib
import numpy as np

MEAN = 0.2860
STD = 0.3530
# smallest and largest value a normalized pixel can have (small margin for rounding)
LOW = (0 - MEAN) / STD - 0.01
HIGH = (1 - MEAN) / STD + 0.01


def normalize(images):
    # uint8 images (0-255) -> normalized float32, shape (n, 1, 28, 28)
    x = images.astype(np.float32) / 255
    return ((x - MEAN) / STD).reshape(-1, 1, 28, 28).astype(np.float32)


def check_input(image):
    # returns the image as array, raises ValueError with a clear message
    try:
        x = np.array(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise ValueError("image must be a 28x28 list of numbers")
    if x.shape != (28, 28):
        raise ValueError(f"image shape must be (28, 28), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("image contains nan or inf")
    if x.min() < LOW or x.max() > HIGH:
        raise ValueError(f"values must be normalized, between {LOW:.2f} and {HIGH:.2f}")
    return x


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def input_hash(x):
    return hashlib.sha256(x.tobytes()).hexdigest()[:16]
