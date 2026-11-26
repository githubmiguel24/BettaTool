"""Loss functions for two-stage HRNet training."""

from training.losses.gaussian_nll import gaussian_nll_loss
from training.losses.heatmap_kl import heatmap_kl_loss

__all__ = ["gaussian_nll_loss", "heatmap_kl_loss"]
