import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss, accuracy_score


def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 10) -> tuple:
    """Computes Expected Calibration Error (ECE) and bin statistics."""
    confidences = np.max(y_probs, axis=1)
    predictions = np.argmax(y_probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs = [], []

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(conf_in_bin - acc_in_bin) * prop_in_bin
            bin_accs.append(acc_in_bin)
            bin_confs.append(conf_in_bin)
        else:
            bin_accs.append(0.0)
            bin_confs.append((bin_boundaries[i] + bin_boundaries[i + 1]) / 2)

    return float(ece), bin_confs, bin_accs


def plot_reliability_diagram(y_true: np.ndarray, y_probs: np.ndarray, save_path: str):
    ece, bin_confs, bin_accs = compute_ece(y_true, y_probs)
    plt.figure(figsize=(6.5, 5.5), dpi=150)
    plt.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect Calibration")
    plt.bar(
        bin_confs,
        bin_accs,
        width=0.085,
        alpha=0.85,
        color="#0f766e",
        edgecolor="#0f172a",
        label=f"DiaGuard Calibrated (ECE = {ece:.4f})",
    )
    plt.xlabel("Predicted Confidence", fontsize=11)
    plt.ylabel("Empirical Accuracy", fontsize=11)
    plt.title("DiaGuard Clinical Reliability Diagram", fontsize=13, fontweight="bold")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_risk_coverage_curve(
    y_true: np.ndarray, y_probs: np.ndarray, uncertainties: np.ndarray, save_path: str
):
    """Plots selective prediction accuracy as uncertain cases are referred to clinicians."""
    predictions = np.argmax(y_probs, axis=1)
    sorted_idx = np.argsort(uncertainties)  # Most certain predictions first
    y_true_sorted = y_true[sorted_idx]
    preds_sorted = predictions[sorted_idx]

    coverages = np.linspace(0.50, 1.00, 25)
    selective_accs = []

    for cov in coverages:
        k = max(1, int(len(y_true) * cov))
        selective_accs.append(accuracy_score(y_true_sorted[:k], preds_sorted[:k]) * 100.0)

    plt.figure(figsize=(6.5, 5.0), dpi=150)
    plt.plot(coverages * 100, selective_accs, marker="o", linewidth=2.2, color="#1d4ed8")
    plt.xlabel("Automated Screening Coverage (%)", fontsize=11)
    plt.ylabel("Diagnostic Accuracy on Accepted Cases (%)", fontsize=11)
    plt.title("Risk–Coverage Curve (Selective Clinical Abstention)", fontsize=12, fontweight="bold")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)

    # Tip: Replace this synthetic benchmark with your saved DiaGuard validation arrays:
    # y_true = np.load("val_targets.npy")
    # y_probs = np.load("val_probs.npy")
    rng = np.random.default_rng(42)
    n_samples = 400
    y_true_demo = rng.integers(0, 2, size=n_samples)
    raw_conf = rng.beta(8.5, 1.4, size=n_samples)
    y_probs_demo = np.zeros((n_samples, 2))
    for i, (yt, c) in enumerate(zip(y_true_demo, raw_conf)):
        pred = yt if rng.random() < c else 1 - yt
        y_probs_demo[i, pred] = c
        y_probs_demo[i, 1 - pred] = 1.0 - c

    entropies_demo = -np.sum(y_probs_demo * np.log(np.clip(y_probs_demo, 1e-12, 1.0)), axis=1)

    ece_val, _, _ = compute_ece(y_true_demo, y_probs_demo)
    brier_val = brier_score_loss(y_true_demo, y_probs_demo[:, 1])

    plot_reliability_diagram(y_true_demo, y_probs_demo, "plots/reliability_diagram.png")
    plot_risk_coverage_curve(
        y_true_demo, y_probs_demo, entropies_demo, "plots/risk_coverage_curve.png"
    )
    print(f"Generated plots/ | ECE: {ece_val:.4f} | Brier Score: {brier_val:.4f}")