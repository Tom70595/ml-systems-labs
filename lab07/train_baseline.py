import argparse
import csv
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

# Add lab07 to path so it finds models.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Import data and utils from lab06 since they are exactly the same
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import OversizedCNN
from data import get_dataloaders
from utils import set_seed, save_checkpoint, get_device

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="lab07/configs/baseline.yaml")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--tag", default="baseline")
    return p.parse_args()

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    return running_loss / total, correct / total

def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    set_seed(cfg["seed"])
    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(cfg)
    
    # Initialize the Oversized CNN
    model = OversizedCNN(num_classes=cfg["model"]["num_classes"]).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["training"]["lr"])

    # MLflow
    import mlflow
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    mlflow.start_run(run_name=f"OversizedCNN-{args.tag}")
    mlflow.log_params({"batch_size": cfg["data"]["batch_size"], "lr": cfg["training"]["lr"], "params": sum(p.numel() for p in model.parameters())})

    os.makedirs("lab07/results", exist_ok=True)
    results_path = f"lab07/results/train_{args.tag}.csv"
    with open(results_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "time_s"])

    epochs = cfg["training"]["epochs"]
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0

        print(f"Epoch {epoch}/{epochs} | train_loss {train_loss:.4f} acc {train_acc:.4f} | val_loss {val_loss:.4f} acc {val_acc:.4f} | {dt:.1f}s")
        
        with open(results_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, train_acc, val_loss, val_acc, dt])
            
        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc, "time_s": dt}, step=epoch)

        # Save checkpoint
        ckpt_path = os.path.join(cfg["checkpoint"]["dir"], f"epoch_{epoch}.pt")
        save_checkpoint(ckpt_path, model, optimizer, None, epoch, val_acc, cfg)
        mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test loss {test_loss:.4f} acc {test_acc:.4f}")
    mlflow.log_metric("test_acc", test_acc)
    
    # Save the final model specifically for the next tasks
    torch.save(model.state_dict(), "lab07/checkpoints/teacher_baseline.pt")
    print("Saved final baseline to lab07/checkpoints/teacher_baseline.pt")
    mlflow.end_run()

if __name__ == "__main__":
    main()