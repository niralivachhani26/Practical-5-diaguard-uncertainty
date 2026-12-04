import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def enable_mc_dropout(model: nn.Module):
    """Enable only Dropout layers during inference while keeping BatchNorm in eval mode."""
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.AlphaDropout)):
            module.train()


class DiaGuardUncertaintyWrapper:
    """
    Wraps trained DiaGuard PyTorch checkpoints (ResNet-50 DR / EfficientNet-V2-S DFU)
    with Monte Carlo Dropout sampling, Temperature Scaling, Predictive Entropy,
    and Clinical Selective Abstention.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        mc_passes: int = 20,
        temperature: float = 1.25,
        entropy_threshold: float = 0.45,
    ):
        self.model = model.to(device)
        self.device = device
        self.mc_passes = mc_passes
        self.temperature = temperature
        self.entropy_threshold = entropy_threshold

    @staticmethod
    def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
        """Computes Shannon entropy H(y|x) across predicted class probabilities."""
        probs = np.clip(probs, eps, 1.0)
        return float(-np.sum(probs * np.log(probs)))

    @torch.no_grad()
    def predict_with_uncertainty(self, image_tensor: torch.Tensor) -> dict:
        """
        Runs T stochastic forward passes to estimate epistemic & aleatoric uncertainty.
        Args:
            image_tensor: Shape (1, C, H, W)
        Returns:
            Dictionary with calibrated probabilities, epistemic variance,
            predictive entropy, 95% confidence interval, and clinical triage status.
        """
        self.model.eval()
        enable_mc_dropout(self.model)

        image_tensor = image_tensor.to(self.device)
        mc_probs = []

        for _ in range(self.mc_passes):
            logits = self.model(image_tensor) / self.temperature
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            mc_probs.append(probs)

        mc_probs = np.stack(mc_probs, axis=0)  # (T, num_classes)
        mean_probs = mc_probs.mean(axis=0)
        std_probs = mc_probs.std(axis=0)

        pred_class = int(np.argmax(mean_probs))
        confidence = float(mean_probs[pred_class])
        epistemic_std = float(std_probs[pred_class])
        entropy = self.predictive_entropy(mean_probs)

        # Normalized entropy in [0, 1]
        num_classes = mean_probs.shape[0]
        norm_entropy = entropy / np.log(num_classes)

        ci_lower = max(0.0, confidence - 1.96 * epistemic_std)
        ci_upper = min(1.0, confidence + 1.96 * epistemic_std)

        abstain = norm_entropy > self.entropy_threshold
        triage_status = (
            "ABSTAIN — Refer to Specialist (High Uncertainty)"
            if abstain
            else "AUTOMATED SCREENING APPROVED"
        )

        return {
            "predicted_class": pred_class,
            "calibrated_confidence": round(confidence, 4),
            "ci_95": [round(ci_lower, 4), round(ci_upper, 4)],
            "epistemic_std": round(epistemic_std, 4),
            "normalized_entropy": round(float(norm_entropy), 4),
            "abstain": abstain,
            "triage_status": triage_status,
            "mean_probabilities": np.round(mean_probs, 4).tolist(),
        }


if __name__ == "__main__":
    # Quick standalone verification with a dummy classifier containing Dropout
    demo_model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 224 * 224, 64),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(64, 2),
    )
    wrapper = DiaGuardUncertaintyWrapper(demo_model, device="cpu", mc_passes=20)
    sample_scan = torch.randn(1, 3, 224, 224)
    result = wrapper.predict_with_uncertainty(sample_scan)
    print("Sample DiaGuard-UQ Inference Result:")
    for k, v in result.items():
        print(f"  {k}: {v}")