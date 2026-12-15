import os
import sys
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from data import get_dataloaders
from utils import get_device, set_seed

MAX_EVAL = 1000

def fgsm_attack(model, images, labels, epsilon, criterion):
    images = images.clone().detach().requires_grad_(True)
    outputs = model(images)
    loss = criterion(outputs, labels)
    model.zero_grad()
    loss.backward()
    grad_sign = images.grad.data.sign()
    adv = images + epsilon * grad_sign
    return torch.clamp(adv, 0, 1).detach()

def evaluate(model, loader, device, epsilon=0.0):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if epsilon > 0:
            images = fgsm_attack(model, images, labels, epsilon, criterion)
        with torch.no_grad():
            preds = model(images).argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        if total >= MAX_EVAL:
            break
    return correct / total

def adversarial_train(model, train_loader, device, epochs=3, eps_train=0.03):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    for ep in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # 50% clean + 50% adversarial
            half = images.size(0) // 2
            clean_imgs = images[:half]
            clean_lbls = labels[:half]
            adv_imgs = fgsm_attack(model, images[half:], labels[half:], eps_train, criterion)
            adv_lbls = labels[half:]

            all_imgs = torch.cat([clean_imgs, adv_imgs])
            all_lbls = torch.cat([clean_lbls, adv_lbls])

            optimizer.zero_grad()
            loss = criterion(model(all_imgs), all_lbls)
            loss.backward()
            optimizer.step()
        print(f"Adv-training epoch {ep+1}/{epochs} done")

def main():
    os.makedirs("lab11/results", exist_ok=True)
    set_seed(42)
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    train_loader, _, test_loader = get_dataloaders(cfg)
    device = get_device()

    # 1. Standard model (already trained)
    model_std = SmallCNN().to(device)
    model_std.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt", map_location=device))

    epsilons = [0, 0.01, 0.02, 0.05, 0.1]
    print("\n=== Standard model under FGSM ===")
    std_acc = []
    for eps in epsilons:
        acc = evaluate(model_std, test_loader, device, epsilon=eps)
        print(f"eps={eps}: {acc:.4f}")
        std_acc.append((eps, acc))

    # 2. Adversarial training
    print("\n=== Adversarial training (eps=0.03, 50/50 clean/adv) ===")
    model_rob = copy.deepcopy(model_std)
    t0 = time.time()
    adversarial_train(model_rob, train_loader, device, epochs=3, eps_train=0.03)
    print(f"Adversarial training took {time.time()-t0:.1f}s")
    torch.save(model_rob.state_dict(), "lab11/results/student_adv_trained.pt")

    print("\n=== Robust model under FGSM ===")
    rob_acc = []
    for eps in epsilons:
        acc = evaluate(model_rob, test_loader, device, epsilon=eps)
        print(f"eps={eps}: {acc:.4f}")
        rob_acc.append((eps, acc))

    # 3. Plot
    plt.figure()
    plt.plot([e for e, _ in std_acc], [a for _, a in std_acc], marker='o', label="Standard model")
    plt.plot([e for e, _ in rob_acc], [a for _, a in rob_acc], marker='o', label="Adversarially trained")
    plt.xlabel("FGSM epsilon")
    plt.ylabel("Accuracy")
    plt.title("Task 2: Clean vs Robust Accuracy Trade-off")
    plt.legend()
    plt.grid(True)
    plt.savefig("lab11/results/fgsm_tradeoff.png", dpi=120)
    print("\nSaved lab11/results/fgsm_tradeoff.png")

if __name__ == "__main__":
    main()
