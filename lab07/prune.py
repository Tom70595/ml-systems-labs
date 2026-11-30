import argparse
import copy
import csv
import os
import sys
import time
import torch.nn.utils.prune as prune
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import OversizedCNN
from data import get_dataloaders
from utils import set_seed, get_device

def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            pred = model(images).argmax(1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / total

def measure_latency(model, device):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28).to(device)
    # Warmup
    for _ in range(10): model(dummy)
    # Time
    t0 = time.perf_counter()
    for _ in range(100): model(dummy)
    return (time.perf_counter() - t0) / 100 * 1000  # ms

def fine_tune(model, train_loader, device, epochs=3):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # lower LR for fine-tuning
    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

def apply_global_pruning(model, amount):
    # Apply magnitude pruning globally to Conv2d and Linear layers
    parameters_to_prune = [
        (module, 'weight') for module in model.modules() 
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=torch.nn.utils.prune.L1Unstructured,
        amount=amount
    )

def main():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    device = get_device()
    
    train_loader, _, test_loader = get_dataloaders(cfg)
    
    # Load the trained teacher model
    base_model = OversizedCNN().to(device)
    base_model.load_state_dict(torch.load("lab07/checkpoints/teacher_baseline.pt"))
    
    sparsities = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95]
    results = []
    
    print("\n=== Starting Global Magnitude Pruning ===")
    for sparsity in sparsities:
        model = copy.deepcopy(base_model)
        
        if sparsity > 0.0:
            apply_global_pruning(model, amount=sparsity)
            fine_tune(model, train_loader, device, epochs=3)
            
        # Calculate actual sparsity (number of zero weights)
        total_weights = sum(p.numel() for p in model.parameters() if p.requires_grad)
        zero_weights = sum(torch.sum(p == 0).item() for p in model.parameters() if p.requires_grad)
        actual_sparsity = zero_weights / total_weights if total_weights > 0 else 0
        
        acc = evaluate(model, test_loader, device)
        lat = measure_latency(model, device)
        
        print(f"Sparsity {sparsity*100:.0f}% | Acc: {acc:.4f} | Latency: {lat:.3f} ms")
        results.append({"target_sparsity": sparsity, "actual_sparsity": actual_sparsity, "acc": acc, "latency_ms": lat})

    # Save results
    os.makedirs("lab07/results", exist_ok=True)
    with open("lab07/results/pruning.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["target_sparsity", "actual_sparsity", "acc", "latency_ms"])
        w.writeheader()
        w.writerows(results)

    # Plot
    xs = [r["target_sparsity"] * 100 for r in results]
    ys = [r["acc"] for r in results]
    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Sparsity (%)")
    plt.ylabel("Test Accuracy")
    plt.title("Task 2: Global Magnitude Pruning")
    plt.grid(True)
    plt.savefig("lab07/results/pruning_curve.png", dpi=120, bbox_inches="tight")
    print("Saved lab07/results/pruning.csv and pruning_curve.png")

if __name__ == "__main__":
    main()