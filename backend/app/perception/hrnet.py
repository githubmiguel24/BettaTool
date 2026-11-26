from __future__ import annotations

import logging
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from app.perception.geometry import AffineTransform
from app.perception.heatmap import soft_argmax
from app.perception.hrnet_backbone import HRNetW32Backbone
from app.perception.keypoints import NUM_KEYPOINTS

logger = logging.getLogger(__name__)

SIGMA_MIN_PX = 0.5
SIGMA_MAX_PX = 64.0
RHO_MAX = 0.95
COVARIANCE_EPS = 1e-3
HEATMAP_STRIDE = 4  


def build_backbone(source: str = "auto", backbone_name: str = "hrnet_w32") -> tuple[nn.Module, int]:
    # bulds the hrNet backbon. tries timm first then fals back to custom
    if source not in {"auto", "timm", "custom"}:
        raise ValueError(f"Unknown backbone_source: {source!r}")

    if source in ("auto", "timm"):
        try:
            import timm  # noqa: PLC0415
        except ImportError:
            if source == "timm" or backbone_name != "hrnet_w32":
                raise
            warnings.warn(
                "timm not instaled. falling back to custom hrnet without pretraining. "
                "u should rly install timm for better results.",
                stacklevel=2,
            )
        else:
            backbone = timm.create_model(
                backbone_name,
                pretrained=True,
                features_only=True,
                feature_location="",
                out_indices=(1, 2, 3, 4),
            )

            reductions = backbone.feature_info.reduction()
            if reductions[0] != HEATMAP_STRIDE:
                raise RuntimeError(
                    f"timm {backbone_name} returned a highest-resolution feature map at stride "
                    f"{reductions[0]}, but this model requires stride {HEATMAP_STRIDE} "
                    f"(strides returned: {reductions}). Refusing to build a backbone whose "
                    "output resolution silently disagrees with the heatmap targets."
                )

            out_channels = sum(backbone.feature_info.channels())
            if backbone_name == "hrnet_w32" and out_channels != HRNetW32Backbone.out_channels:
                warnings.warn(
                    f"timm hrnet_w32 fused to {out_channels} channels but the self-contained "
                    f"backbone defines {HRNetW32Backbone.out_channels}. The heads size themselves "
                    "from whichever backbone loaded, so this runs, though the two paths are no "
                    "longer interchangeable; check the installed timm version.",
                    stacklevel=2,
                )
            return _TimmFeatureWrapper(backbone), out_channels

    if backbone_name != "hrnet_w32":
        raise ValueError(f"Custom fallback backbone only supports 'hrnet_w32', got {backbone_name!r}")
    backbone = HRNetW32Backbone()
    return backbone, backbone.out_channels


class _TimmFeatureWrapper(nn.Module):
    #Fuses timm's four HRNet branch outputs into one stride-4 feature map.

    def __init__(self, timm_backbone: nn.Module) -> None:
        super().__init__()
        self.timm_backbone = timm_backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = self.timm_backbone(x)
        target_hw = branches[0].shape[-2:]
        fused = [branches[0]] + [
            F.interpolate(branch, size=target_hw, mode="bilinear", align_corners=False)
            for branch in branches[1:]
        ]
        return torch.cat(fused, dim=1)


class HeatmapMeanHead(nn.Module):
    # 1x1 conv (or optional 3x3 refine + 1x1 conv) to get spatial softMax normalized heatmaps
    def __init__(self, in_ch: int, num_keypoints: int, refine_conv: bool = False) -> None:
        super().__init__()
        if refine_conv:
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, num_keypoints, kernel_size=1),
            )
        else:
            self.conv = nn.Conv2d(in_ch, num_keypoints, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.conv(features)
        b, k, h, w = raw.shape
        return torch.softmax(raw.view(b, k, -1), dim=-1).view(b, k, h, w)


class CovarianceHead(nn.Module):
    # predicts 2x2 covarianc per keypoint using global and local featurs (plus optional keypoint identity embedding)
    def __init__(
        self,
        in_ch: int,
        num_keypoints: int,
        hidden_ch: int = 128,
        keypoint_embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.keypoint_embedding_dim = int(keypoint_embedding_dim)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        if self.keypoint_embedding_dim > 0:
            self.kp_embed = nn.Embedding(num_keypoints, self.keypoint_embedding_dim)
        else:
            self.kp_embed = None
        # global and locl feats combined (+ optional keypoint identity embedding)
        self.mlp = nn.Sequential(
            nn.Linear(in_ch * 2 + self.keypoint_embedding_dim, hidden_ch),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_ch, 3),
        )

    def forward(self, features: torch.Tensor, mu_heatmap_space: torch.Tensor) -> torch.Tensor:
        b, c, h, w = features.shape
        k = mu_heatmap_space.shape[1]

        global_feat = self.global_pool(features).view(b, 1, c).expand(b, k, c)

        # sample feat map at mean
        norm_x = (mu_heatmap_space[..., 0] / max(w - 1, 1)) * 2 - 1
        norm_y = (mu_heatmap_space[..., 1] / max(h - 1, 1)) * 2 - 1
        grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(2)
        sampled = F.grid_sample(features, grid, align_corners=True, mode="bilinear", padding_mode="border")
        local_feat = sampled.squeeze(-1).permute(0, 2, 1)

        parts = [global_feat, local_feat]
        if self.kp_embed is not None:
            kp_ids = torch.arange(k, device=features.device)
            parts.append(self.kp_embed(kp_ids).unsqueeze(0).expand(b, -1, -1))
        combined = torch.cat(parts, dim=-1)
        params = self.mlp(combined)

        sigma_x = self._clamped_sigma(params[..., 0])
        sigma_y = self._clamped_sigma(params[..., 1])
        rho = torch.tanh(params[..., 2]) * RHO_MAX

        # predict sigm in crop space directly
        cov = torch.zeros(b, k, 2, 2, device=params.device, dtype=params.dtype)
        cov[..., 0, 0] = sigma_x**2
        cov[..., 1, 1] = sigma_y**2
        off_diag = rho * sigma_x * sigma_y
        cov[..., 0, 1] = off_diag
        cov[..., 1, 0] = off_diag
        return cov

    @staticmethod
    def _clamped_sigma(raw: torch.Tensor) -> torch.Tensor:
        sigma = F.softplus(raw) + COVARIANCE_EPS
        return sigma.clamp(min=SIGMA_MIN_PX, max=SIGMA_MAX_PX)


class HRNetKeypointDetector(nn.Module):
    # Main hrnet keypoint moduel. returns heatmaps and covs
    def __init__(
        self,
        num_keypoints: int = NUM_KEYPOINTS,
        backbone_source: str = "auto",
        detach_mu_for_covariance: bool = True,
        detach_features_for_covariance: bool = False,
        keypoint_embedding_dim: int = 0,
        backbone_name: str = "hrnet_w32",
        refine_heatmap_head: bool = False,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.detach_mu_for_covariance = detach_mu_for_covariance
        self.detach_features_for_covariance = detach_features_for_covariance
        self.keypoint_embedding_dim = keypoint_embedding_dim
        self.backbone_name = backbone_name
        self.refine_heatmap_head = refine_heatmap_head

        self.backbone, feat_ch = build_backbone(backbone_source, backbone_name=backbone_name)
        self.heatmap_head = HeatmapMeanHead(feat_ch, num_keypoints, refine_conv=refine_heatmap_head)
        self.covariance_head = CovarianceHead(
            feat_ch,
            num_keypoints,
            keypoint_embedding_dim=keypoint_embedding_dim,
        )

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(image)
        heatmaps = self.heatmap_head(features)

        mu_heatmap_space = soft_argmax(heatmaps)
        mu_for_cov = mu_heatmap_space.detach() if self.detach_mu_for_covariance else mu_heatmap_space
        feat_for_cov = features.detach() if self.detach_features_for_covariance else features

        covariances = self.covariance_head(feat_for_cov, mu_for_cov)

        return heatmaps, covariances

    def load_state_dict(self, state_dict, *args, **kwargs):
        # checkpoints up to v3 still carry weights for the removed visibility head
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("visibility_head.")}
        return super().load_state_dict(state_dict, *args, **kwargs)

    @staticmethod
    def mu_to_crop_space(mu_heatmap_space: torch.Tensor) -> torch.Tensor:
        # convrt soft argmax out to crop space
        return mu_heatmap_space * HEATMAP_STRIDE