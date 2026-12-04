# Practical 5: DiaGuard-UQ — Uncertainty Quantification & Selective Clinical Abstention

**Author:** Nirali Kaneriya (`Kaneriya, N.`)  
**ORCID:** [0009-0006-4777-630X](https://orcid.org/0009-0006-4777-630X)  
**Primary Preprint DOI:** [10.5281/zenodo.24419798](https://doi.org/10.5281/zenodo.24419798)

---

## Overview
High diagnostic accuracy alone is insufficient for safe clinical deployment: medical AI models must recognize when an input scan is ambiguous, low-quality, or out-of-distribution (OOD) and defer to a human specialist.

**Practical-5 (`DiaGuard-UQ`)** extends the multi-modal *DiaGuard* screening framework (`Practical-1` through `Practical-4`) with:
1. **Monte Carlo Dropout & Temperature Scaling:** Estimates epistemic variance and calibrated class probabilities across $T=20$ stochastic forward passes without retraining baseline checkpoints (`ResNet-50` DR and `EfficientNet-V2-S` DFU).
2. **Normalized Predictive Entropy Triage:** Automatically flags high-uncertainty scans (`normalized_entropy > 0.45`) with an **`ABSTAIN — Refer to Specialist`** trigger.
3. **Clinical Calibration Benchmarks:** Evaluates Expected Calibration Error (ECE), Brier Score, and Risk–Coverage trade-offs.

---

## DiaGuard Research Portfolio Series
* **Practical 1:** Retinal & Plantar Image Preprocessing and Photometric-Safe Augmentation
* **Practical 2:** 5-Stage Diabetic Retinopathy Grading (`ResNet-50`)
* **Practical 3:** Binary Diabetic Foot Ulcer Screening (`EfficientNet-V2-S` — 0.9985 ROC-AUC, 98.06% Sensitivity)
* **Practical 4:** Full-Stack FastAPI Clinical Inference Portal with Real-Time Grad-CAM (`Practical-4-diaguard-portal`)
* **Practical 5 (This Repo):** Uncertainty Quantification, Calibration & Selective Clinical Abstention (`Practical-5-diaguard-uncertainty`)

---

## Quick Start
```bash
pip install -r requirements.txt
python uncertainty_engine.py
python evaluate_calibration.py