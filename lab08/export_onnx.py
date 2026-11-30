import os
import sys
import time
import torch
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from utils import get_device

def main():
    device = get_device()
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load("lab07/checkpoints/student_plain.pt"))
    model.eval()

    # 1. Create dummy input
    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    
    # 2. Export to ONNX
    onnx_path = "lab08/model.onnx"
    torch.onnx.export(
        model, dummy_input, onnx_path,
        export_params=True, opset_version=11,
        input_names=['input'], output_names=['output']
    )
    print(f"Exported ONNX model to {onnx_path}")
    
    # 3. Check numerical agreement
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()
        
    ort_session = ort.InferenceSession(onnx_path)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_out = ort_session.run(None, ort_inputs)[0]
    
    diff = np.max(np.abs(torch_out - ort_out))
    print(f"Max difference between PyTorch and ONNX: {diff:.8f}")
    assert diff < 1e-4, "ONNX output mismatch!"
    print("✅ ONNX validation passed (< 1e-4).")

    # 4. Measure ONNX Runtime Latency
    t0 = time.perf_counter()
    for _ in range(100):
        ort_session.run(None, ort_inputs)
    lat = (time.perf_counter() - t0) / 100 * 1000
    print(f"ONNX Runtime Latency: {lat:.3f} ms")

if __name__ == "__main__":
    main()