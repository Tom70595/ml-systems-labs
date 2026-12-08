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

    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    throughputs = []

    for bs in batch_sizes:
        dummy_input = torch.randn(bs, 1, 28, 28).to(device)
        for _ in range(5): model(dummy_input)

        t0 = time.perf_counter()
        reps = 20
        with torch.no_grad():
            for _ in range(reps): model(dummy_input)
        total_time = time.perf_counter() - t0
        
        throughput = (bs * reps) / total_time
        throughputs.append(throughput)
        print(f"Batch Size {bs}: {throughput:.1f} images/sec")

    plt.figure()
    plt.plot(batch_sizes, throughputs, marker='o')
    plt.title("Task 3: Throughput vs Batch Size")
    plt.xlabel("Batch Size")
    plt.ylabel("Throughput (images/sec)")
    plt.grid(True)
    plt.savefig("lab09/results/throughput_plot.png")
    print("Saved lab09/results/throughput_plot.png")

if __name__ == "__main__":
    main()
