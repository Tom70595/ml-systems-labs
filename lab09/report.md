Lab 9: Benchmarking and Acceleration Results
Task 1: Benchmark Protocol
The protocol was documented in lab09/protocol.md. The workload was single-sample inference for the Fashion-MNIST SmallCNN. We used 10 warm-up runs, 100 timed repetitions, and controlled conditions (minimal background processes).

Task 2: Single-Sample Latency & Cold Starts

p50: 0.526 ms

p95: 0.578 ms

p99: 0.889 ms

Analysis: There is a significant jump between p50 and p99. This is due to cold-start effects (the first few runs being slower) and OS context-switching (the CPU occasionally pausing the Python process to handle background Codespace tasks).

Task 3: Throughput vs. Batch Size
Throughput increased steadily from batch size 1 up to batch size 64 (5,479 images/sec) and then slightly dropped at 128 (5,364 images/sec). The plateau indicates the CPU cores are fully saturated and the memory bus is maxed out.

Task 4: CPU Thread Scaling

1 Thread: 0.155 sec

2 Threads: 0.161 sec

4 Threads: 0.229 sec

8 Threads: 0.307 sec

Analysis: Scaling is negative past 2 threads. Because the Codespace only has 2 available CPU cores, asking PyTorch to spawn 4 or 8 threads causes massive context-switching overhead, making the workload slower than single-threaded execution.

Task 5: Roofline Classification

Matrix Multiplication (Compute-bound): Achieved ~187 GFLOP/s at size 1024. This is near the peak compute limit of the virtualized CPU.

Element-wise Add (Memory-bound): Achieved only ~18 GB/s at best, dropping to 5.14 GB/s for massive arrays.

Analysis: The machine is heavily compute-bound for large math operations but heavily memory-bound for simple array additions. This explains why increasing threads didn't help—the CPU was waiting on RAM, not math.

Task 6: Energy and Carbon Estimates

Inference (1000 runs): 0.00000479 kg CO2

Training (1 batch): 0.00000563 kg CO2

Limitations: These are estimates because CodeCarbon uses a hardcoded CPU TDP (42.5W) rather than actual power meter readings. Furthermore, because this is an Azure cloud server, it falls back to country-level carbon intensity averages, which may not reflect the actual green energy mix powering the data center.

Task 7: PyTorch vs. ONNX Runtime

PyTorch p50: 0.484 ms

ONNX p50: 0.056 ms

Analysis: ONNX Runtime was ~9x faster. This difference massively exceeds run-to-run variation. PyTorch carries overhead for dynamic graphs and autograd (training features), while ONNX optimizes the static graph for pure inference speed.