import os
import sys
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from data import get_dataloaders
from utils import get_device

MAX_IMAGES = 2000  # keep evaluation fast on CPU

def evaluate(model, loader, device, corrupt_fn=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if corrupt_fn:
                images = corrupt_fn(images)
            preds = model(images).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            if total >= MAX_IMAGES:
                break
    return correct / total

def add_noise(images, sigma):
    return torch.clamp(images + torch.randn_like(images) * sigma, 0, 1)

def add_blur(images, radius):
    if radius == 0:
        return images
    k = int(radius) * 2 + 1
    return torch.nn.functional.avg_pool2d(images, kernel_size=k, stride=1, padding=k // 2)

def adjust_brightness(images, factor):
    return torch.clamp(images * factor, 0, 1)

def main():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    _, _, test_loader = get_dataloaders(cfg)
    device = get_device()

    model = SmallCNN().to(device)
    model.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt", map_location=device))
    model.eval()

    print("=== Baseline clean accuracy ===")
    clean_acc = evaluate(model, test_loader, device)
    print(f"Clean: {clean_acc:.4f}")

    print("\n=== Gaussian noise ===")
    noise_acc = []
    for sigma in [0, 0.05, 0.1, 0.2]:
        acc = evaluate(model, test_loader, device, lambda x, s=sigma: add_noise(x, s))
        print(f"sigma={sigma}: {acc:.4f}")
        noise_acc.append((sigma, acc))

    print("\n=== Blur ===")
    blur_acc = []
    for r in [0, 1, 2]:
        acc = evaluate(model, test_loader, device, lambda x, r=r: add_blur(x, r))
        print(f"radius={r}: {acc:.4f}")
        blur_acc.append((r, acc))

    print("\n=== Brightness ===")
    bright_acc = []
    for f in [0.5, 0.75, 1.0, 1.25, 1.5]:
        acc = evaluate(model, test_loader, device, lambda x, f=f: adjust_brightness(x, f))
        print(f"factor={f}: {acc:.4f}")
        bright_acc.append((f, acc))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot([s for s, _ in noise_acc], [a for _, a in noise_acc], marker='o')
    axes[0].set_title("Gaussian Noise"); axes[0].set_xlabel("sigma"); axes[0].set_ylabel("accuracy")
    axes[1].plot([r for r, _ in blur_acc], [a for _, a in blur_acc], marker='o')
    axes[1].set_title("Blur"); axes[1].set_xlabel("radius")
    axes[2].plot([f for f, _ in bright_acc], [a for _, a in bright_acc], marker='o')
    axes[2].set_title("Brightness"); axes[2].set_xlabel("factor")
    for ax in axes: ax.grid(True)
    plt.tight_layout()
    plt.savefig("lab11/results/corruptions.png", dpi=120)
    print("\nSaved lab11/results/corruptions.png")

if __name__ == "__main__":
    main()
