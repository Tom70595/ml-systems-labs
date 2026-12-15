import pytest
from fastapi.testclient import TestClient
import sys
import os
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lab06'))

import app as app_module
from app import app, load_model
from data import get_dataloaders

# Manually trigger startup so model is loaded for TestClient
load_model()

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_invalid_shape():
    bad_data = [[0.0] * 10 for _ in range(10)]
    response = client.post("/predict", json={"data": bad_data})
    assert response.status_code == 400
    assert "28x28" in response.json()["detail"]

def test_predict_valid():
    good_data = [[0.0] * 28 for _ in range(28)]
    response = client.post("/predict", json={"data": good_data})
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert len(response.json()["probabilities"]) == 10

def test_regression_accuracy():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    _, _, test_loader = get_dataloaders(cfg)
    
    correct = 0
    total = 0
    
    for images, labels in test_loader:
        for i in range(images.size(0)):
            if total >= 1000: break
            img = images[i].squeeze().tolist()
            label = labels[i].item()
            
            response = client.post("/predict", json={"data": img})
            pred = response.json()["prediction"]
            
            if pred == label:
                correct += 1
            total += 1
        if total >= 1000: break

    accuracy = correct / total
    print(f"Regression Accuracy: {accuracy:.4f}")
    assert accuracy >= 0.85, f"Accuracy dropped below threshold: {accuracy}"