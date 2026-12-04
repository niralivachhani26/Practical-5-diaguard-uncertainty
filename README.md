# DiaGuard-UQ: Uncertainty Quantification, Calibration & Selective Clinical Abstention

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Zenodo Preprint](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24419798-blue)](https://doi.org/10.5281/zenodo.24419798)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--4777--630X-A6CE39?style=flat&logo=orcid&logoColor=white)](https://orcid.org/0009-0006-4777-630X)

**DiaGuard-UQ (`Practical-5`)** extends the multi-modal *DiaGuard* screening framework (`Practical-1` through `Practical-4`) with post-hoc **epistemic uncertainty quantification**, **temperature-scaled probability calibration**, and **entropy-driven selective clinical abstention**. Instead of forcing overconfident predictions on ambiguous, blurry, or out-of-distribution (OOD) scans, the engine automatically flags high-uncertainty inputs for human specialist review.

---

## 📌 Executive Summary & Clinical Motivation

Standard deep neural networks frequently produce high softmax confidence scores even when presented with degraded fundus photography, poor plantar lighting, or unseen pathology. In safety-critical diabetic triage, uncalibrated confidence risks missed referrals.

**DiaGuard-UQ** resolves this bottleneck by offering:
1. **Zero-Retraining Stochastic Inference:** Activates Dropout layers during inference ($T = 20$ Monte Carlo forward passes) while keeping Batch Normalization layers locked in `eval()` mode—preserving exact baseline weights (`ResNet-50` DR and `EfficientNet-V2-S` DFU).
2. **Temperature-Scaled Calibration:** Softens overconfident logits ($z / \tau$) to align predicted confidence with empirical diagnostic accuracy.
3. **Selective Clinical Abstention:** Computes normalized Shannon predictive entropy and triggers an **`ABSTAIN — Refer to Specialist`** flag whenever normalized entropy exceeds the clinical safety threshold ($\hat{H} > 0.45$).
4. **Calibration & Risk–Coverage Telemetry:** Quantifies Expected Calibration Error (ECE), Brier Score, and selective diagnostic accuracy across coverage operating points.

---

## 🛠 System Architecture

                 +----------------------------------------+
                 |       Input Clinical Scan (224x224)    |
                 +-------------------+--------------------+
                                     |
                                     v
                 +-------------------+--------------------+
                 |  DiaGuard Pre-Trained Backbone         |
                 |  (BatchNorm=eval, Dropout=active)      |
                 +-------------------+--------------------+
                                     |
                    +----------------+----------------+
                    |   T = 20 Stochastic Forward     |
                    |   Passes + Temperature Scaling  |
                    +----------------+----------------+
                                     |
                    +----------------+----------------+
                    |                                 |
                    v                                 v
    +---------------+---------------+ +---------------+---------------+
    |   Calibrated Mean Confidence  | |  Epistemic Std & Normalized   |
    |   & 95% Confidence Interval   | |  Predictive Entropy H_norm    |
    +---------------+---------------+ +---------------+---------------+
                    |                                 |
                    +----------------+----------------+
                                     |
                                     v
                 +-------------------+--------------------+
                 |   Clinical Triage Decision Gate        |
                 |   H_norm > 0.45 -> ABSTAIN (Refer)     |
                 |   H_norm <= 0.45 -> APPROVED           |
                 +----------------------------------------+

---

## ⚙️ Mathematical Formulations

### 1. Monte Carlo Dropout & Temperature Scaling
Given input image $x$, $T = 20$ stochastic forward passes are executed with active dropout masks $\omega_t$ and temperature scalar $\tau = 1.25$:
$$\hat{p}(y = c \mid x) = \frac{1}{T} \sum_{t=1}^{T} \text{Softmax}\left(\frac{f_{\omega_t}(x)}{\tau}\right)_c$$
Epistemic uncertainty is captured via predictive standard deviation $\sigma_c$ across stochastic passes, yielding a 95% confidence interval $\hat{p}_c \pm 1.96\sigma_c$.

### 2. Normalized Predictive Entropy & Abstention Rule
Total predictive uncertainty across $C$ diagnostic classes is measured via Shannon entropy normalized to $[0, 1]$:
$$\hat{H}(y \mid x) = -\frac{1}{\ln(C)} \sum_{c=1}^{C} \hat{p}_c \ln(\hat{p}_c)$$
An automated abstention decision $A(x)$ is triggered if $\hat{H}(y \mid x) > \theta_{\text{abstain}}$ ($\theta_{\text{abstain}} = 0.45$).

### 3. Expected Calibration Error (ECE)
Predictions are partitioned into $M = 10$ confidence bins $B_m$ to measure alignment between empirical accuracy $\text{acc}(B_m)$ and mean confidence $\text{conf}(B_m)$:
$$\text{ECE} = \sum_{m=1}^{M} \frac{\vert{}B_m\vert{}}{N} \left\vert{} \text{acc}(B_m) - \text{conf}(B_m) \right\vert{}$$

---

## 📊 Calibration & Selective Triage Benchmarks

### Reliability Diagram (Confidence vs. Empirical Accuracy)
![Reliability Diagram](plots/reliability_diagram.png)

### Risk–Coverage Curve (Selective Clinical Abstention)
![Risk Coverage Curve](plots/risk_coverage_curve.png)

---

## 📁 Repository Structure

```text
Practical-5-diaguard-uncertainty/
├── plots/
│   ├── reliability_diagram.png     # Calibrated confidence vs. empirical accuracy curve
│   └── risk_coverage_curve.png     # Selective accuracy across automated coverage thresholds
├── evaluate_calibration.py         # ECE, Brier Score & Matplotlib benchmark generator
├── uncertainty_engine.py           # DiaGuardUncertaintyWrapper (MC Dropout + Entropy Triage)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Excludes cache, virtualenvs & large binary weights
└── README.md                       # Project documentation

🚀 Quick Start Guide
1. Clone the Repository
Bash
git clone [https://github.com/niralivachhani26/Practical-5-diaguard-uncertainty.git](https://github.com/niralivachhani26/Practical-5-diaguard-uncertainty.git)
cd Practical-5-diaguard-uncertainty
2. Set Up Virtual Environment & Dependencies
Bash
python -m venv venv
.\venv\Scripts\activate        # Windows
# source venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
3. Run Uncertainty Engine & Calibration Benchmarks
Bash
python uncertainty_engine.py
python evaluate_calibration.py
Sample Telemetry Output (JSON)
JSON
{
  "predicted_class": 1,
  "calibrated_confidence": 0.9612,
  "ci_95": [0.9284, 0.9940],
  "epistemic_std": 0.0167,
  "normalized_entropy": 0.2371,
  "abstain": false,
  "triage_status": "AUTOMATED SCREENING APPROVED"
}
🔗 DiaGuard Research Portfolio Series
Practical 1: Retinal & Plantar Image Preprocessing and Photometric-Safe Augmentation

Practical 2: 5-Stage Diabetic Retinopathy Grading (ResNet-50)

Practical 3: Binary Diabetic Foot Ulcer Screening (EfficientNet-V2-S — 0.9985 ROC-AUC, 98.06% Sensitivity)

Practical 4: Full-Stack FastAPI Clinical Inference Portal with Real-Time Grad-CAM (Practical-4-diaguard-portal)

Practical 5 (This Repo): Uncertainty Quantification, Calibration & Selective Clinical Abstention (Practical-5-diaguard-uncertainty)

📄 Citation & Attribution
If you use this framework, uncertainty wrapper, or benchmark code in your research, please cite the primary preprint:

Code snippet
@article{kaneriya2026diaguard,
  title     = {DiaGuard: An Explainable Multi-Modal Deep Learning Framework for Joint Diabetic Retinopathy and Foot Ulcer Risk Screening},
  author    = {Kaneriya, Nirali},
  journal   = {Zenodo Preprint},
  year      = {2026},
  doi       = {10.5281/zenodo.24419798},
  url       = {[https://doi.org/10.5281/zenodo.24419798](https://doi.org/10.5281/zenodo.24419798)}
}
👤 Author & Contact
Nirali Kaneriya (Published under research name: Kaneriya, N.)

Independent Medical AI Researcher

Surat, Gujarat, India

📧 Email: vnirali261997@gmail.com

🆔 ORCID: 0009-0006-4777-630X

💻 GitHub: @niralivachhani26


---

### 2. Recommended Updates to Your `Practical-4-diaguard-portal` README

In your **Practical-4** README text above, there are 4 small placeholders/typos worth updating so it matches Practical-5 and your CV/Proposal:

1. **Zenodo Badge (Line 7):** Replace the placeholder link `[https://zenodo.org/](https://zenodo.org/)` with your live DOI badge:
   ```markdown
   [![Zenodo Preprint](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24419798-blue)](https://doi.org/10.5281/zenodo.24419798)
BibTeX Citation (Bottom): Replace 10.5281/zenodo.xxxxxxx with 10.5281/zenodo.24419798 and update the author name to Kaneriya, Nirali.

Author Block (Bottom): Update Nirali Vachhani to Nirali Kaneriya and fix the octokit GitHub: typo to 💻 GitHub: (also add your ORCID link 0009-0006-4777-630X).

Add a 1-line link to Practical-5: Under System Architecture or Citation, mention: "Extended with Monte Carlo Dropout uncertainty quantification and selective abstention in Practical-5-diaguard-uncertainty."
