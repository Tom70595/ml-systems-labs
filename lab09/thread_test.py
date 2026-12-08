import os
import sys
import time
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
    dummy_input = torch.randn(32, 1, 28, 28).to(device)

    thread_counts = [1, 2, 4, 8]
    times = []

    for threads in thread_counts:
        torch.set_num_threads(threads)
        for _ in range(5): model(dummy_input)
        
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(20): model(dummy_input)
        times.append(time.perf_counter() - t0)
        print(f"Threads {threads}: {times[-1]:.3f} sec")

    speedups = [times[0] / t for t in times]

    plt.figure()
    plt.plot(thread_counts, speedups, marker='o', label="Actual Speedup")
    plt.plot(thread_counts, thread_counts, linestyle='--', label="Ideal Linear Speedup")
    plt.title("Task 4: CPU Thread Scaling")
    plt.xlabel("Threads")
    plt.ylabel("Speedup")
    plt.legend()
    plt.grid(True)
    plt.savefig("lab09/results/thread_scaling.png")
    print("Saved lab09/results/thread_scaling.png")

if __name__ == "__main__":
    main()
