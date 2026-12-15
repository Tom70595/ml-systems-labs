# Agriculture Project Report: Tomato Leaf Disease Classification

## 1. Problem
Small-scale farmers and local growers need fast, low-cost detection of plant leaf diseases without relying on cloud connectivity. A lightweight image classifier running locally on a CPU edge device can classify leaf images in real time under strict latency and size budgets.

## 2. Dataset
PlantVillage subset (RGB leaf images) with 4 tomato classes:
- Tomato___Bacterial_spot
- Tomato___Early_blight
- Tomato___Late_blight
- Tomato___healthy

Images resized to 64x64, standard RGB normalization, split 80/10/10 with seed 42:
- Train: 4,400 images
- Val: 550 images
- Test: 550 images

## 3. Model
PlantCNN (548,516 parameters):
- 3 conv blocks (16 -> 32 -> 64 channels) with ReLU + MaxPool
- Classifier: Flatten -> Linear(4096, 128) -> ReLU -> Linear(128, 4)

## 4. Training
- Optimizer: Adam (lr=1e-3)
- Loss: CrossEntropyLoss
- Epochs: 5
- Batch size: 64
- Best checkpoint selected by validation accuracy

## 5. Results

| Metric | Value | Target |
|---|---|---|
| Test accuracy | 92.55% | >= 89% |
| Batch-1 latency (CPU) | 1.40 ms | <= 50 ms |
| Model size | 2.10 MB | <= 5 MB |
| Parameters | 548,516 | - |

Per-epoch progress:
- Epoch 1: train 74.18% / val 82.73%
- Epoch 2: train 86.95% / val 87.45%
- Epoch 3: train 90.61% / val 89.82%
- Epoch 4: train 94.09% / val 90.55%
- Epoch 5: train 95.80% / val 94.36%

All deployment constraints are satisfied with margin.

## 6. How to Reproduce
```bash
source .venv/bin/activate
python project/train_plant.py