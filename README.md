# bettafish

**Uncertainty-Aware Neuro-Symbolic Morphometrics for Rule-Based Halfmoon Longfin Betta Fish Assessment**  
(Group 4, PUP-CCIS thesis)

A web tool that grades a lateral photo of a Halfmoon Longfin betta against five International Betta Congress (IBC) form
rules (caudal spread angle, dorsal / anal / caudal fin-to-body ratios, anal fin length-to-width ratio). Instead of
forcing a verdict, it tells the user when it is not sure enough to decide.

How it works, in three tiers:

1. **Perceptual:** an automatic YOLO fish detector (`backend/models/betta_detector.pt`) crops around the betta with 15% fin-preserving padding, and the **HRNet-W32 v4** model (`backend/models/betta_hrnet_w32_v4.pt`, with aligned Horizontal-Flip TTA) predicts 13 keypoints and a 2x2 covariance for each landmark's uncertainty.
2. **Analytical:** the five IBC measurements are computed from the keypoints, and keypoint uncertainty is propagated into each measurement as a margin of error (numerical Jacobian propagation, ISO GUM, `k = 2`). The Threshold Sensitivity Index (TSI) gives the largest keypoint error, in pixels, that each rule can tolerate.
3. **Decisional:** the IBC rule engine labels each measurement. If the model's predicted keypoint error is below the TSI the result is **Confident Pass** or **Confident Fault**; otherwise it is **Defer to Judge** and a human decides.

## Quick Start & Documentation

See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for the complete technical reference, dataset & split audit, deployed calibration settings, verified benchmark results, and evaluation commands.

```powershell
# Run consolidated unit tests (from backend/)
..\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Start backend API (from backend/)
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

> **Note on MFLD Comparison:** The standalone `mfld-net/train.py` uses a different annotation format, landmark schema, and split procedure. Do not use a random MFLD split to claim a paired comparison against the frozen HRNet test set; aligned comparison scripts live in `backend/training/mfld_full_comparison.py` and `backend/training/export_mfld_benchmark.py`.
