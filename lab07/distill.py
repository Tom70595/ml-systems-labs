import argparse
import csv
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import OversizedCNN, SmallCNN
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
    for _ in range(10): model(dummy)
    t0 = time.perf_counter()
    for _ in range(100): model(dummy)
    return (time.perf_counter() - t0) / 100 * 1000

# The Distillation Loss Function
def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.5):
    # 1. Standard Cross Entropy with hard labels
    hard_loss = F.cross_entropy(student_logits, labels)
    
    # 2. KL Divergence with soft teacher labels
    # We apply temperature T to both
    soft_student = F.log_softmax(student_logits / T, dim=1)
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T * T)
    
    # 3. Combine them
    return alpha * hard_loss + (1 - alpha) * soft_loss

def train_epoch(student, teacher, loader, optimizer, device, use_teacher=True):
    student.train()
    if teacher: teacher.eval()
    
    running_loss = 0.0
    total = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        student_logits = student(images)
        
        if use_teacher:
            with torch.no_grad():
                teacher_logits = teacher(images)
            loss = distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.5)
        else:
            loss = F.cross_entropy(student_logits, labels)
            
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        total += labels.size(0)
        
    return running_loss / total

def main():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    device = get_device()
    
    train_loader, _, test_loader = get_dataloaders(cfg)
    
    # 1. Load Teacher (688k params)
    teacher = OversizedCNN().to(device)
    teacher.load_state_dict(torch.load("lab07/checkpoints/teacher_baseline.pt"))
    teacher.eval()

    epochs = 5 # Let's give the student 5 epochs to learn
    
    results = []
    
    # We will train two students: one with the teacher, one without
    for use_teacher in [False, True]:
        mode_name = "Distilled" if use_teacher else "Plain"
        print(f"\n=== Training {mode_name} Student ===")
        
        # 2. Create Student (131k params)
        student = SmallCNN().to(device)
        optimizer = optim.Adam(student.parameters(), lr=1e-3)
        
        for epoch in range(1, epochs + 1):
            loss = train_epoch(student, teacher, train_loader, optimizer, device, use_teacher)
            val_acc = evaluate(student, test_loader, device)
            print(f"Epoch {epoch}/{epochs} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")
            
        lat = measure_latency(student, device)
        # Save the final student models
        torch.save(student.state_dict(), f"lab07/checkpoints/student_{mode_name.lower()}.pt")
        results.append({"mode": mode_name, "acc": val_acc, "latency_ms": lat, "params": sum(p.numel() for p in student.parameters())})

    # Save to CSV
    with open("lab07/results/distillation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "acc", "latency_ms", "params"])
        w.writeheader()
        w.writerows(results)
    print("\nSaved lab07/results/distillation.csv")

if __name__ == "__main__":
    main()