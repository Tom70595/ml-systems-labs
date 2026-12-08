# Benchmark Protocol
- **Workload:** Single-sample inference for Fashion-MNIST CNN.
- **Metric:** Latency percentiles (p50, p95, p99) and Throughput (images/sec).
- **Setup:** Warm-up = 10 runs. Repetitions = 100. Seed = 42.
- **Controlled Conditions:** VS Code terminal closed except for test, Codespace CPU load minimal.
- **Checklist:** Single variable changed per test, multiple runs averaged.