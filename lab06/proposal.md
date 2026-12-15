# Individual Project Proposal — Lab 6

**Student:** Tinomudaishe Tom  
**Student ID:** 70595  

## Problem
Small-scale farmers and local growers often cannot rely on constant cloud connectivity or expensive hardware to detect plant diseases early. A lightweight image classifier running locally on a cheap edge device (such as a basic CPU or a mobile-class processor) can classify leaf images in real time while staying within strict latency and memory limits.

## Dataset
A subset of the PlantVillage / New Plant Diseases dataset (RGB leaf images). To keep training feasible on CPU hardware, I will select a balanced subset of 4 classes (1 healthy and 3 common diseases) and resize images to 64x64. The data will be split into train, validation, and test sets using a fixed seed (42) and standard RGB normalization.

## Model
An adapted version of the Lab 3 Small CNN taking 3x64x64 RGB inputs, compared against a small MLP baseline. Baseline target is around 90% validation accuracy on the selected subset.

## Success Metric
Validation accuracy >= 89% after optimization (within about 1% of the FP32 baseline).

## Deployment Constraints
- Inference latency <= 50 ms per image (batch 1, CPU)
- Model size <= 5 MB
- Target hardware: CPU-only edge device / mobile-class processor

## Planned Optimization
Post-training INT8 dynamic quantization, along with evaluation of pruning and knowledge distillation (from Labs 7-8). I will compare FP32, INT8, pruned, and distilled variants across accuracy, latency, and model size to select the best deployment candidate.

## Deliverables
- Reproducible YAML-driven training pipeline
- Trained baseline model and metrics.json
- Optimized (quantized) model artifact
- FastAPI inference service with tests and CI
- Accuracy, latency, and size comparison table
