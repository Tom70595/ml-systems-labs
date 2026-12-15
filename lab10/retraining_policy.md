# Retraining Policy

## Trigger Conditions
1. **Drift alert for 3 consecutive days** — KS-test p < 0.01 on input distribution for three consecutive days → open retraining ticket.
2. **Accuracy drop > 5%** — rolling 7-day accuracy falls >5% below baseline threshold (0.85) → retrain immediately.
3. **Data volume threshold** — retrain if >10k new labeled samples accumulated.

## Retraining Procedure
1. Freeze current model as reference checkpoint.
2. Re-run `lab06/train.py` with updated config and new data.
3. Re-run `lab10/tests/test_api.py` for regression validation.
4. Deploy only if regression test passes (accuracy ≥ 0.85).
5. Monitor drift for 7 days post-deployment.

## Technical Debt Sources
1. **Data pipeline coupling** — `lab06/data.py` is imported by both training and serving code; a change in normalization (mean/std) must be mirrored in both places or inference silently breaks.
2. **Hardcoded model path** — `app.py` points to a fixed checkpoint path (`lab07/checkpoints/student_plain.pt`). Any retrained model must overwrite this file or the serving config must be updated manually.
3. **No schema versioning** — the `/predict` JSON schema is fixed but has no version field, so future changes could break existing clients.