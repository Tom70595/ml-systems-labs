import time
import numpy as np
import torch

def main():
    print("=== Task 5: Roofline Experiment ===")
    device = torch.device("cpu")
    
    # 1. Matrix Multiplication (Compute-bound)
    print("\n--- Matrix Multiplication (Compute-bound) ---")
    sizes = [128, 256, 512, 1024, 2048]
    for n in sizes:
        A = torch.randn(n, n)
        B = torch.randn(n, n)
        
        # Warmup
        torch.matmul(A, B)
        
        # Time
        t0 = time.perf_counter()
        for _ in range(5):
            torch.matmul(A, B)
        dt = (time.perf_counter() - t0) / 5
        
        # FLOPs = 2 * n^3
        flops = 2 * (n ** 3)
        achieved_flops = flops / dt
        print(f"Size {n}: {dt:.4f} sec | Achieved: {achieved_flops / 1e9:.2f} GFLOP/s")

    # 2. Element-wise Add (Memory-bound)
    print("\n--- Element-wise Add (Memory-bound) ---")
    sizes_mem = [100000, 500000, 1000000, 5000000, 10000000]
    for N in sizes_mem:
        A = torch.randn(N)
        B = torch.randn(N)
        
        # Warmup
        C = A + B
        
        # Time
        t0 = time.perf_counter()
        for _ in range(5):
            C = A + B
        dt = (time.perf_counter() - t0) / 5
        
        # Memory bandwidth = (3 arrays * 4 bytes) * N / time
        bytes_moved = 3 * 4 * N
        achieved_bw = bytes_moved / dt
        print(f"Size {N}: {dt:.4f} sec | Achieved: {achieved_bw / 1e9:.2f} GB/s")

if __name__ == "__main__":
    main()