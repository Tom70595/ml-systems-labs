import os
import sys
import time
import numpy as np
import torch
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from utils import get_device

def benchmark_torch(model, dummy_input, reps=100):
    model.eval()
    # Warmup
    for _ in range(10):
        model(dummy_input)
    
    latencies = []
    with torch.no_grad():
        for _ in range(reps):
            t0 = time.perf_counter()
            model(dummy_input)
            latencies.append((time.perf_counter() - t0) * 1000)
    return latencies

def benchmark_onnx(session, input_data, reps=100):
    # Warmup
    for _ in range(10):
        session.run(None, {"input": input_data})
        
    latencies = []
    for _ in range(reps):
        t0 = time.perf_counter()
        session.run(None, {"input": input_data})
        latencies.append((time.perf_counter() - t0) * 1000)
    return latencies

def main():
    device = get_device()
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt"))
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    
    # 1. Benchmark PyTorch
    print("Benchmarking PyTorch...")
    torch_latencies = benchmark_torch(model, dummy_input)

    # 2. Export and Benchmark ONNX
    onnx_path = "lab09/model.onnx"
    torch.onnx.export(model, dummy_input, onnx_path, 
                      input_names=['input'], output_names=['output'], 
                      opset_version=11)
    
    print("Benchmarking ONNX Runtime...")
    ort_session = ort.InferenceSession(onnx_path)
    onnx_input = {"input": dummy_input.numpy()}
    # We need to adapt the benchmark function slightly for ONNX
    for _ in range(10): ort_session.run(None, onnx_input)
    onnx_latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        ort_session.run(None, onnx_input)
        onnx_latencies.append((time.perf_counter() - t0) * 1000)

    # 3. Calculate stats
    p50_torch = np.percentile(torch_latencies, 50)
    p50_onnx = np.percentile(onnx_latencies, 50)
    
    print(f"\nPyTorch p50: {p50_torch:.3f} ms")
    print(f"ONNX p50:    {p50_onnx:.3f} ms")
    
    diff = abs(p50_torch - p50_onnx)
    print(f"Difference:  {diff:.3f} ms")

    # 4. Plot
    plt.figure()
    plt.boxplot([torch_latencies, onnx_latencies], labels=['PyTorch', 'ONNX Runtime'])
    plt.title("Task 7: PyTorch vs ONNX Runtime Latency")
    plt.ylabel("Latency (ms)")
    plt.grid(True)
    plt.savefig("lab09/results/onnx_vs_pytorch.png")
    print("Saved lab09/results/onnx_vs_pytorch.png")

if __name__ == "__main__":
    main()