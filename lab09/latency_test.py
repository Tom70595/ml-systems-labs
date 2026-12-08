import os
import sys
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from utils import get_device

def main():
    os.makedirs("lab09/results", exist_ok=True)
    device = get_device()
    model = SmallCNN().to(device)
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28).to(device)

    for _ in range(10): model(dummy_input)

    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        model(dummy_input)
        latencies.append((time.perf_counter() - t0) * 1000)

    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)

    print(f"=== Single-Sample Latency (ms) ===")
    print(f"p50: {p50:.3f} ms")
    print(f"p95: {p95:.3f} ms")
    print(f"p99: {p99:.3f} ms")

    plt.figure()
    plt.hist(latencies, bins=20, edgecolor='black')
    plt.title("Task 2: Single-Sample Latency Histogram")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.savefig("lab09/results/latency_hist.png")
    print("Saved lab09/results/latency_hist.png")

if __name__ == "__main__":
    main()
