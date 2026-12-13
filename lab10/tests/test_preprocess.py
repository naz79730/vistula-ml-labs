import numpy as np
import pytest

from preprocess import normalize, check_input, softmax


def test_normalize_shape_and_range():
    x = normalize(np.array([[[0] * 28] * 28, [[255] * 28] * 28], dtype=np.uint8))
    assert x.shape == (2, 1, 28, 28)
    assert x.dtype == np.float32
    assert abs(x.min() - (0 - 0.2860) / 0.3530) < 1e-5
    assert abs(x.max() - (1 - 0.2860) / 0.3530) < 1e-5


def test_check_input_ok():
    assert check_input(np.zeros((28, 28)).tolist()).shape == (28, 28)


@pytest.mark.parametrize("bad", [np.zeros((27, 28)).tolist(), np.full((28, 28), 50.0).tolist(),
                                 [[1, 2], [3]], np.full((28, 28), np.nan).tolist()])
def test_check_input_bad(bad):
    with pytest.raises(ValueError):
        check_input(bad)


def test_softmax_sums_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert abs(p.sum() - 1) < 1e-6
