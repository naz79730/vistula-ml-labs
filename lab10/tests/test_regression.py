import os
import onnxruntime as ort
from torchvision import datasets

from preprocess import normalize

# Lab 8 accuracy of the distilled model was 0.8987
THRESHOLD = float(os.environ.get("ACC_THRESHOLD", 0.8987 - 0.02))


def test_accuracy_on_1000_test_images():
    test = datasets.FashionMNIST(root="data", train=False, download=True)
    x = normalize(test.data[:1000].numpy())
    y = test.targets[:1000].numpy()
    session = ort.InferenceSession("lab10/model/model.onnx", providers=["CPUExecutionProvider"])
    accuracy = (session.run(None, {"x": x})[0].argmax(1) == y).mean()
    print("accuracy", accuracy)
    assert accuracy >= THRESHOLD
