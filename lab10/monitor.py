import os
import json
import numpy as np
from scipy.stats import ks_2samp
import torch
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from data import get_dataloaders
import yaml

os.makedirs("lab10/logs", exist_ok=True)

# 1. Build reference distribution from training data
def get_reference_stats():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    train_loader, _, _ = get_dataloaders(cfg)
    images, _ = next(iter(train_loader))
    # Mean pixel value per image (one scalar per image)
    ref = images.mean(dim=[1, 2, 3]).numpy()
    return ref

reference = get_reference_stats()
print(f"Reference stats: mean={reference.mean():.4f}, std={reference.std():.4f}")

# 2. Simulate recent requests (from logs) — or shift them
def simulate_recent_inputs(shift=0.0):
    # Take 500 random images from training set
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    train_loader, _, _ = get_dataloaders(cfg)
    images, _ = next(iter(train_loader))
    recent = images.mean(dim=[1, 2, 3]).numpy()
    return recent + shift

# 3. KS test and drift alert
def check_drift(recent, reference, label="normal"):
    stat, p_value = ks_2samp(reference, recent)
    alert = bool(p_value < 0.01)
    result = {
        "label": label,
        "ks_statistic": float(stat),
        "p_value": float(p_value),
        "alert": bool(alert),
        "message": "DRIFT DETECTED - trigger retraining review" if alert else "No drift"
    }
    with open("lab10/logs/drift_alerts.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"[{label}] KS={stat:.4f}, p={p_value:.6f} → {result['message']}")
    return result

print("\n--- Normal input distribution ---")
check_drift(simulate_recent_inputs(shift=0.0), reference, label="normal")

print("\n--- Shifted input distribution (simulating drift) ---")
check_drift(simulate_recent_inputs(shift=0.5), reference, label="drifted")