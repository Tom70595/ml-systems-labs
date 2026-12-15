import os
import sys
import time
import json
import hashlib
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
from models import SmallCNN

app = FastAPI(title="Fashion-MNIST Inference API")

# 1. Load the model ONCE on startup
MODEL_PATH = "lab07/checkpoints/student_plain.pt"
model = None

@app.on_event("startup")
def load_model():
    global model
    model = SmallCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    print(f"Model loaded from {MODEL_PATH}")

# Define input schema (Task 1)
class PredictRequest(BaseModel):
    data: List[List[float]] # 28x28 list of lists

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
        
    t0 = time.perf_counter()
    
    # 2. Validate input shape
    try:
        tensor_data = torch.tensor(request.data, dtype=torch.float32)
        if tensor_data.shape != (28, 28):
            raise HTTPException(status_code=400, detail="Input must be a 28x28 array.")
        
        # Add batch and channel dims -> [1, 1, 28, 28]
        tensor_data = tensor_data.unsqueeze(0).unsqueeze(0)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid input format: {str(e)}")

    # 3. Inference
    with torch.no_grad():
        logits = model(tensor_data)
        probs = F.softmax(logits, dim=1).squeeze().tolist()
        
    pred_class = int(torch.argmax(torch.tensor(probs)).item())
    confidence = float(max(probs))
    latency = (time.perf_counter() - t0) * 1000 # ms
    
    # 4. Task 6: Log the request
    input_hash = hashlib.md5(str(request.data).encode()).hexdigest()
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "input_hash": input_hash,
        "prediction": pred_class,
        "confidence": confidence,
        "latency_ms": latency
    }
    os.makedirs("lab10/logs", exist_ok=True)
    with open("lab10/logs/requests.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {
        "prediction": pred_class,
        "probabilities": probs,
        "latency_ms": latency
    }