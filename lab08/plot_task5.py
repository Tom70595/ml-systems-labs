import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Data from our experiments
variants = ["FP32 Baseline", "Dynamic Quant", "ONNX Runtime", "Pruned 90%"]
latency = [0.523, 0.434, 0.049, 1.595]
size = [0.50, 0.14, 0.50, 0.50]
accuracy = [90.24, 90.22, 90.24, 91.58]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Latency vs Accuracy
ax1.scatter(latency, accuracy, color='blue', s=100)
for i, txt in enumerate(variants):
    ax1.annotate(txt, (latency[i], accuracy[i]), xytext=(5, 5), textcoords='offset points')
ax1.set_xlabel("Latency (ms) - Lower is better")
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Accuracy vs Latency")
ax1.grid(True)

# Plot 2: Size vs Accuracy
ax2.scatter(size, accuracy, color='red', s=100)
for i, txt in enumerate(variants):
    ax2.annotate(txt, (size[i], accuracy[i]), xytext=(5, 5), textcoords='offset points')
ax2.set_xlabel("Model Size (MB) - Lower is better")
ax2.set_ylabel("Accuracy (%)")
ax2.set_title("Accuracy vs Size")
ax2.grid(True)

plt.tight_layout()
plt.savefig("lab08/results/task5_plot.png", dpi=120)
print("Saved plot to lab08/results/task5_plot.png")