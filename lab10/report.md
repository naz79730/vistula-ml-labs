# Lab 10: Deployment and MLOps

## Goal
Serve the model with an API, test it, load test it and monitor it.

## Method
**Model artifact:** the distilled student from Lab 8 exported to ONNX (lab10/model/model.onnx, about 383 KB). Accuracy 0.8987.

**Schema:** input is {"image": 28x28 floats}, normalized with mean 0.2860 and std 0.3530, so values must be between about -0.82 and 2.03. Output is 10 class probabilities and the predicted class. The model is loaded once at start. Wrong shape, wrong range or bad body give a 400 error with a message. GET /health returns the status.

    uvicorn app:app --app-dir lab10/src
    pytest lab10/tests
    bash lab10/src/run_load_test.sh

**Tests:** preprocessing unit tests, API tests with TestClient, drift tests and a regression test on the first 1000 test images (threshold 0.8987 - 0.02 = 0.8787).

## Results
16 tests passed locally and in GitHub Actions (.github/workflows/ci.yml, runs on every push).

| run | threshold | result | link |
|---|---|---|---|
| passing | 0.8787 | 16 passed | https://github.com/naz79730/vistula-ml-labs/actions/runs/49102184111 |
| deliberately failing | 0.99 | 1 failed, 15 passed (accuracy 0.895 < 0.99) | https://github.com/naz79730/vistula-ml-labs/actions/runs/49102370655 |

The failing run was started by hand with the threshold input of the workflow. An earlier run also failed, but by accident: Python 3.11.8 is not available on the newest Ubuntu image, so I pinned ubuntu-22.04.

The regression test gives 0.895 on the first 1000 test images, the 0.8987 from Lab 8 is on all 10000.

Load test with Locust, 30 s for each level, one uvicorn worker, client and server on the same M1 laptop, 0 failed requests (times in ms):

| users | p50 | p95 | p99 | requests/s |
|---|---|---|---|---|
| 1 | 1 | 2 | 2 | 823 |
| 10 | 8 | 12 | 15 | 1102 |
| 50 | 31 | 43 | 51 | 1429 |
| 100 | 64 | 82 | 92 | 1442 |

Compared with offline: ONNX Runtime alone took about 0.03 ms for this model (Lab 8), and the Lab 9 PyTorch baseline had p50 0.24 ms. Over HTTP it is about 1 ms with one user, so most of the time is JSON parsing, validation, logging and the network stack, not the model. Above 50 users throughput stops growing and the latency grows because requests wait in the queue.

**Logging:** every request writes time, input hash, prediction, confidence, latency and input mean to logs/requests.jsonl (the image is not stored).

**Drift demonstration:** 500 normal test images and then 500 images with 0.5 added to the pixels (results/drift.txt, results/simulate.txt, logs/requests.jsonl):

| window | KS p-value | PSI | result | accuracy |
|---|---|---|---|---|
| normal | 0.14 | 0.039 | ok | 0.900 |
| shifted | 2.6e-113 | 2.98 | ALERT | 0.822 |

Alert rule: p < 0.01 or PSI > 0.2, on the mean pixel value compared with the training images.

**Retraining policy:** retrain if the drift alert is raised on 3 days in a row, or if accuracy on newly labelled samples drops by more than 5 points. The function is should_retrain in src/drift.py. In the demonstration accuracy fell by 7.8 points, so this would trigger retraining. The 3 day rule was only tested with unit tests, not over real days.

**Hidden technical debt:**
1. The mean and std are written in the code, separately from the training code. If training changes its normalization, the service will silently give wrong answers. They should be saved together with the model.
2. Drift is only checked on one number (the mean pixel). Other changes, like rotation or blur, can pass without an alert, and the log has no labels, so real accuracy is unknown.

**Project milestone:** a prototype service for my CareScan model is in project/src/app.py (check in project/results/api_check.txt).

## Conclusions
1. The HTTP layer is much slower than the model itself, so making the model smaller would not help the service much.
2. One worker reached about 1400 requests per second. For more users I would add workers, not a bigger model.
3. A simple drift check found the shifted data clearly and also the accuracy really dropped, but it would miss other kinds of change.
