import torch
import torch.nn as nn

def quantize_tensor(w, bits):
    """Manually quantize a tensor to n-bits (symmetric)."""
    q_max = (2 ** (bits - 1)) - 1  # 127 for int8, 7 for 4-bit, 1 for 2-bit
    
    # Per-tensor scaling
    scale = w.abs().max() / q_max
    if scale == 0: scale = 1e-8
    
    # Quantize (round to nearest integer)
    q_w = torch.round(w / scale).clamp(-q_max - 1, q_max)
    
    # Dequantize (map back to float)
    dq_w = q_w * scale
    return dq_w

def main():
    print("=== Task 1: Manual Quantization ===")
    # Create a random weight tensor (simulating a conv layer filter)
    torch.manual_seed(42)
    w = torch.randn(32, 1, 3, 3) * 0.5  # ~32x1x3x3 weights
    
    print(f"Original Tensor MSE: 0.0000 (Baseline)")
    
    for bits in [8, 4, 2]:
        dq_w = quantize_tensor(w, bits)
        mse = torch.mean((w - dq_w) ** 2).item()
        print(f"{bits}-bit Quantization MSE: {mse:.6f}")
        
    # Per-channel scaling (quantizing each filter separately instead of the whole tensor)
    print("\n--- Per-Channel Scaling (8-bit) ---")
    w_per_channel = torch.zeros_like(w)
    for i in range(w.shape[0]):
        w_per_channel[i] = quantize_tensor(w[i], 8)
    mse_pc = torch.mean((w - w_per_channel) ** 2).item()
    print(f"8-bit Per-Channel MSE: {mse_pc:.6f} (Usually lower than per-tensor)")

if __name__ == "__main__":
    main()