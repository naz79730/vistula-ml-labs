import numpy as np
from locust import HttpUser, task

IMAGE = {"image": np.random.default_rng(42).uniform(-0.8, 2.0, (28, 28)).tolist()}


class ApiUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json=IMAGE)
