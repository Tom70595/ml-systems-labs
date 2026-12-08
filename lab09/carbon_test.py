import os
import sys
from codecarbon import EmissionsTracker
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab07'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lab06'))
from models import SmallCNN
from data import get_dataloaders
from utils import get_device
import yaml

def main():
    with open("lab07/configs/baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    
    device = get_device()
    model = SmallCNN().to(device)
    train_loader, _, _ = get_dataloaders(cfg)
    
    # 1. Tracker for inference
    print("Tracking inference energy...")
    tracker = EmissionsTracker(project_name="Inference", measure_power_secs=1, logging_logger=None)
    tracker.start()
    
    model.eval()
    dummy = torch.randn(1, 1, 28, 28).to(device)
    with torch.no_grad():
        for _ in range(1000):
            model(dummy)
            
    emissions_inf = tracker.stop()
    print(f"Inference Emissions: {emissions_inf:.8f} kg CO2")

    # 2. Tracker for training
    print("Tracking training energy...")
    tracker = EmissionsTracker(project_name="Training", measure_power_secs=1, logging_logger=None)
    tracker.start()
    
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Just 1 epoch to save time
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        break # Remove this break to do a full epoch
        
    emissions_train = tracker.stop()
    print(f"Training Emissions (1 batch): {emissions_train:.8f} kg CO2")

if __name__ == "__main__":
    main()