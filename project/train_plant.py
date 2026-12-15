import os, sys, json, time
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))

from data_plant import get_plant_dataloaders
from plant_model import PlantCNN
from utils import set_seed, get_device

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        correct += (model(images).argmax(1) == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        correct += (model(images).argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total

def main():
    set_seed(42)
    device = get_device()

    train_loader, val_loader, test_loader, class_names = get_plant_dataloaders()

    model = PlantCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 5
    best_val = 0.0

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {ep}/{epochs} | loss {tr_loss:.4f} | train acc {tr_acc:.4f} | val acc {val_acc:.4f} | {time.time()-t0:.1f}s")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), "project/plant_baseline.pt")

    test_acc = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {test_acc:.4f}")

    params = sum(p.numel() for p in model.parameters())
    size_mb = os.path.getsize("project/plant_baseline.pt") / (1024 * 1024)

    # Measure latency (batch 1)
    model.eval()
    dummy = torch.randn(1, 3, 64, 64).to(device)
    for _ in range(10): model(dummy)
    t0 = time.perf_counter()
    for _ in range(100): model(dummy)
    latency_ms = (time.perf_counter() - t0) / 100 * 1000

    metrics = {
        "dataset": "PlantVillage-subset",
        "classes": class_names,
        "model": "PlantCNN",
        "params": params,
        "epochs": epochs,
        "test_accuracy": test_acc,
        "latency_ms_batch1": latency_ms,
        "size_mb": size_mb,
        "targets": {"accuracy": 0.89, "latency_ms": 50, "size_mb": 5.0},
    }

    with open("project/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved project/metrics.json:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
