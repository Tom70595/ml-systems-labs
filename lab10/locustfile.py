from locust import HttpUser, task, between
import random

class PredictUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        # Send a random 28x28 image (values 0-1 normalized-ish)
        image = [[random.random() for _ in range(28)] for _ in range(28)]
        self.client.post("/predict", json={"data": image})