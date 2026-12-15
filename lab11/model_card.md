# Model Card — Fashion-MNIST SmallCNN

## Intended Use
Educational / prototype image classifier for 28x28 grayscale Fashion-MNIST clothing items. Intended for CPU inference under edge constraints (<= 50 ms latency, <= 5 MB size). Not for safety-critical, medical, or production decisions.

## Model Details
- Architecture: SmallCNN (2 conv blocks + 2 linear layers), 131k parameters
- Input: 1 x 28 x 28 grayscale, normalized mean 0.2860 / std 0.3530
- Output: 10 class probabilities
- Framework: PyTorch

## Data
- Fashion-MNIST: 60,000 train + 10,000 test
- Split: 55,000 train / 5,000 val / 10,000 test (seed 42)

## Metrics
- Clean test accuracy: ~90.0%
- Batch-1 CPU latency: ~0.5 ms (lab09 offline)
- Model size: ~0.5 MB FP32
- Robustness: accuracy drops under Gaussian noise, blur (radius 2 -> ~70%), brightness shifts, and FGSM attacks
- Adversarial training (eps=0.03, 50/50 clean/adv): clean acc 90.8%, robust acc 75.4% at eps=0.1 (vs 64.7% standard)
- Fairness (Adult dataset baseline, logistic regression): Demographic Parity Difference up to ~0.064, Equalized Odds Difference ~0.043; sample reweighting did not improve both gaps simultaneously (trade-off)

## Limitations
- Trained only on Fashion-MNIST; will not generalize to real-world photos without retraining.
- Sensitive to blur, noise, brightness changes, and adversarial perturbations.
- Quantized INT8 version not fully validated for all edge backends in this report.

## Ethical Considerations
- Not suitable for high-stakes decisions (e.g., identity, hiring, medical triage).
- Fairness metrics on Adult dataset show group-level disparities; any deployment on human data requires mitigation and auditing.
- Data is public benchmark data; no personal data collected by this model.

## Deployment Notes
- Serve via FastAPI (`lab10/app.py`) with input validation and request logging.
- Monitor input drift (KS-test) and retrain if drift persists 3 days or accuracy drops >5%.
- Technical debt: hardcoded checkpoint path, coupled preprocessing constants, no schema versioning.