import os
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))

from models import SmallCNN
from data import get_dataloaders
from utils import get_device
import yaml

def measure_latency(model, device):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28).to(device)
    for _ in range(10): model(dummy)
    t0 = time.perf_counter()
    for _ in range(100): model(dummy)
    return (time.perf_counter() - t0) / 100 * 1000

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

def get_size_mb(model):
    torch.save(model.state_dict(), "temp.pth")
    size = os.path.getsize("temp.pth") / (1024 * 1024)
    os.remove("temp.pth")
    return size

def main():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    device = get_device()
    train_loader, _, test_loader = get_dataloaders(cfg)

    # Load the Plain SmallCNN (FP32)
    model_fp32 = SmallCNN().to(device)
    model_fp32.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt"))
    
    print("=== Baseline FP32 ===")
    acc = evaluate(model_fp32, test_loader, device)
    lat = measure_latency(model_fp32, device)
    size = get_size_mb(model_fp32)
    print(f"Acc: {acc:.4f} | Size: {size:.2f} MB | Lat: {lat:.3f} ms")

    # Task 2: Dynamic Quantization
    print("\n=== Dynamic Quantization (fbgemm) ===")
    model_dynamic = torch.quantization.quantize_dynamic(
        model_fp32, {nn.Linear, nn.Conv2d}, dtype=torch.qint8
    )
    acc_dyn = evaluate(model_dynamic, test_loader, device)
    lat_dyn = measure_latency(model_dynamic, device)
    size_dyn = get_size_mb(model_dynamic)
    print(f"Acc: {acc_dyn:.4f} | Size: {size_dyn:.2f} MB | Lat: {lat_dyn:.3f} ms")

    # Task 3: Static Quantization
    print("\n=== Static Quantization ===")
    # Static quantization requires fusing modules and inserting observers
    model_static = SmallCNN().to(device)
    model_static.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt"))
    
    # Fuse Conv-ReLU layers (optimizes the graph)
    model_static.eval()
    ##model_static = torch.quantization.fuse_modules(model_static, [['features.0'], ['features.1'], ['features.3'], ['features.4']])
    model_static.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model_static, inplace=True)
    
    # Calibrate on 500 images (as requested by lab)
    print("Calibrating on 500 images...")
    calib_count = 0
    for images, _ in train_loader:
        model_static(images.to(device))
        calib_count += images.size(0)
        if calib_count >= 500: break
        
    torch.quantization.convert(model_static, inplace=True)
    
    acc_static = evaluate(model_static, test_loader, device)
    lat_static = measure_latency(model_static, device)
    size_static = get_size_mb(model_static)
    print(f"Acc: {acc_static:.4f} | Size: {size_static:.2f} MB | Lat: {lat_static:.3f} ms")

if __name__ == "__main__":
    main()