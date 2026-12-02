# main pipeline connecting hrnet keypoint detection, uncertainty propagation, and ibc rule evaluation

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from app.perception.geometry import AffineTransform
from app.analytical.main_analytical import (
    assemble_block_covariance,
    combined_uncertainty,
    compute_tsi,
    expanded_uncertainty,
    load_tsi_scales,
    load_uncertainty_scales,
    numerical_jacobian,
    predicted_keypoint_sigma,
)
from app.analytical.morphometrics import MORPHOMETRIC_FUNCTIONS
from app.decisional.rule_engine import CriterionResult, evaluate_criterion, CRITERION_THRESHOLDS
from app.perception.heatmap import soft_argmax
from app.perception.hrnet import HRNetKeypointDetector


BETTA_CLASSIFIER_MODEL = "openai/clip-vit-base-patch32"
BETTA_CANDIDATE_LABELS = (
    "a photo of a Halfmoon Betta fish",
    "a photo of a different fish species like tilapia, catfish, carp, or goldfish",
    "a non-fish image such as a diagram, chart, document, person, or object",
)
BETTA_STAGE_LABELS = (
    "an adult Halfmoon Betta fish with large full flowing fins",
    "a tiny baby Betta fish fry",
    "juvenile Betta fish fry with tiny undeveloped fins",
)
BETTA_MIN_CONFIDENCE = 0.70
BETTA_MIN_STAGE_CONFIDENCE = 0.60

POSE_MIN_PEAK_MEAN = 0.042
POSE_MAX_ENT_MEAN = 4.45
POSE_MAX_EYE_RATIO = 0.28
POSE_MAX_SIG_MEAN = 2.70
POSE_MIN_BODY_LEN_PX = 60.0


def _extract_clip_tensor(output) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(output, attr, None)
        if val is not None:
            return val
    return output[0]


class _BettaClipGate:
    """Cached CLIP zero-shot gate with precomputed text embeddings on target device."""

    def __init__(self, device_str: str) -> None:
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(device_str)
        try:
            self.processor = CLIPProcessor.from_pretrained(BETTA_CLASSIFIER_MODEL, local_files_only=True)
            self.model = CLIPModel.from_pretrained(BETTA_CLASSIFIER_MODEL, local_files_only=True)
        except OSError:
            self.processor = CLIPProcessor.from_pretrained(BETTA_CLASSIFIER_MODEL)
            self.model = CLIPModel.from_pretrained(BETTA_CLASSIFIER_MODEL)

        self.model = self.model.to(self.device).eval()
        self.text_features = self._encode_prompts(BETTA_CANDIDATE_LABELS)
        self.stage_text_features = self._encode_prompts(BETTA_STAGE_LABELS)

        # Warm CUDA kernels at startup so the first upload is fast
        self.predict_checks(Image.new("RGB", (224, 224)))

    @torch.no_grad()
    def _encode_prompts(self, prompts: tuple[str, ...]) -> torch.Tensor:
        text_inputs = self.processor(text=list(prompts), return_tensors="pt", padding=True)
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        feats = _extract_clip_tensor(self.model.get_text_features(**text_inputs))
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def predict_checks(self, raw_image) -> tuple[int, float, int, float]:
        img_inputs = self.processor(images=raw_image, return_tensors="pt")
        img_inputs = {k: v.to(self.device) for k, v in img_inputs.items()}
        img_feats = _extract_clip_tensor(self.model.get_image_features(**img_inputs))
        img_feats = F.normalize(img_feats, dim=-1)
        logit_scale = self.model.logit_scale.exp()

        probs_species = (logit_scale * (img_feats @ self.text_features.T)).softmax(dim=-1)[0]
        probs_stage = (logit_scale * (img_feats @ self.stage_text_features.T)).softmax(dim=-1)[0]
        sp_idx = int(torch.argmax(probs_species).item())
        st_idx = int(torch.argmax(probs_stage).item())
        return sp_idx, float(probs_species[sp_idx].item()), st_idx, float(probs_stage[st_idx].item())

    def predict(self, raw_image) -> tuple[int, float]:
        sp_idx, sp_conf, _, _ = self.predict_checks(raw_image)
        return sp_idx, sp_conf


@lru_cache(maxsize=2)
def _load_betta_gate(device_str: str) -> _BettaClipGate:
    return _BettaClipGate(device_str)


def _clip_device_for(requested: str | None = None) -> str:
    from app.core.config import settings
    from app.perception.loader import _resolve_device

    return _resolve_device(requested or settings.device)


def preload_betta_classifier(device: str | None = None) -> None:
    _load_betta_gate(_clip_device_for(device))


def verify_betta_image(raw_image, device: str | None = None) -> None:
    sp_idx, sp_conf, st_idx, st_conf = _load_betta_gate(_clip_device_for(device)).predict_checks(raw_image)
    print("\n[IDENTIFICATION CHECK]")
    print(f"  subject    : {BETTA_CANDIDATE_LABELS[sp_idx]}  ({sp_conf:.3f})")
    print(f"  life stage : {BETTA_STAGE_LABELS[st_idx]}  ({st_conf:.3f})")
    if sp_idx != 0 or sp_conf < BETTA_MIN_CONFIDENCE:
        raise ValueError("This image is probably not a betta fish. Please upload a clear side-profile photo of a Halfmoon Betta.")
    if st_idx != 0 or st_conf < BETTA_MIN_STAGE_CONFIDENCE:
        raise ValueError("This image appears to be a Betta fry or juvenile fish. Please upload an adult Halfmoon Longfin Betta in full lateral flare.")


def _verify_lateral_pose(raw_heatmaps: torch.Tensor, raw_covariances: torch.Tensor) -> None:
    """Reject front-facing, tightly curled, or blurry out-of-distribution poses before running downstream scoring."""
    hm = raw_heatmaps[0]
    peak_mean = float(hm.amax(dim=(-1, -2)).mean().item())
    ent_mean = float((-(hm * hm.clamp_min(1e-12).log()).sum(dim=(-1, -2))).mean().item())

    mu = HRNetKeypointDetector.mu_to_crop_space(soft_argmax(raw_heatmaps))[0].cpu().numpy()
    ped_mid = 0.5 * (mu[5] + mu[6])
    body_len = float(np.linalg.norm(ped_mid - mu[0]))
    eye_ratio = float(np.linalg.norm(mu[1] - mu[0])) / max(body_len, 1e-6)

    cov_np = raw_covariances[0].cpu().numpy()
    sig_mean = float(np.sqrt(np.clip(np.diagonal(cov_np, axis1=-2, axis2=-1).mean(axis=-1), 0.0, None)).mean())

    print("\n[POSE CHECK]")
    print(f"  heatmap peak {peak_mean:.3f}   entropy {ent_mean:.3f}   eye ratio {eye_ratio:.3f}")
    print(f"  mean sigma {sig_mean:.3f} px   body length {body_len:.1f} px")

    if (
        peak_mean < POSE_MIN_PEAK_MEAN
        or ent_mean > POSE_MAX_ENT_MEAN
        or eye_ratio > POSE_MAX_EYE_RATIO
        or sig_mean > POSE_MAX_SIG_MEAN
        or body_len < POSE_MIN_BODY_LEN_PX
    ):
        raise ValueError(
            "Unclear pose or not a lateral side-profile flare. Please upload a clear side-profile photo of an adult Halfmoon Betta in full flare."
        )


@dataclass
class PipelineOutput:
    # holds full output for a single image in the target coordinate space

    criteria: list[CriterionResult]
    keypoints: np.ndarray  # (K, 2)
    covariances: np.ndarray  # (K, 2, 2)


def _align_flipped_heatmap(hm_flip: torch.Tensor, shift_hm_px: float = 0.75) -> torch.Tensor:
    """Flip 2D heatmap horizontally and align by +0.75 heatmap px (matching 383 - 4*x crop symmetry)."""
    hm_back = torch.flip(hm_flip, dims=[-1])
    b, _, h, w = hm_back.shape
    xs = torch.arange(w, device=hm_back.device, dtype=hm_back.dtype) - shift_hm_px
    ys = torch.arange(h, device=hm_back.device, dtype=hm_back.dtype)
    norm_x = (xs / (w - 1)) * 2.0 - 1.0
    norm_y = (ys / (h - 1)) * 2.0 - 1.0
    grid_y, grid_x = torch.meshgrid(norm_y, norm_x, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    shifted = F.grid_sample(hm_back, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return shifted / shifted.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-12)


class AssessmentPipeline:
    # sets up model on device and loads the per-criterion uncertainty scales
    def __init__(
        self,
        model: HRNetKeypointDetector,
        device: str = "cpu",
        uncertainty_scales: dict[str, float] | None = None,
        tsi_scales: dict[str, float] | None = None,
        use_flip_tta: bool = True,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.use_flip_tta = use_flip_tta
        # per-criterion post-hoc U scale; None -> read the measurement_factor block of the config, {} -> all 1.0
        self.uncertainty_scales = load_uncertainty_scales() if uncertainty_scales is None else uncertainty_scales
        # per-criterion scale on sigma_hat for the TSI gate, fitted on val, same measurement_factor block
        self.tsi_scales = load_tsi_scales() if tsi_scales is None else tsi_scales

    @torch.no_grad()
    def analyze(self, image_tensor: torch.Tensor, raw_image) -> list[CriterionResult]:
        # wrapper around analyze_detailed that just returns the criteria list
        return self.analyze_detailed(image_tensor, raw_image=raw_image).criteria

    @torch.no_grad()
    def analyze_detailed(
        self,
        image_tensor: torch.Tensor,
        raw_image = None, # Make it optional
        to_original: AffineTransform | None = None,
        check_pose: bool = False,
    ) -> PipelineOutput:

        # Only run the gatekeeper if a raw_image is actually provided
        if raw_image is not None:
            verify_betta_image(raw_image, device=self.device)

        # runs the image tensor through detection, uncertainty math, and threshold checks
        image_on_device = image_tensor.to(self.device)
        heatmaps, covariances = self.model(image_on_device)
        print("\n[HRNET OUTPUT]")
        print(f"  input tensor : {tuple(image_on_device.shape)}")
        print(f"  heatmaps     : {tuple(heatmaps.shape)}")
        print(f"  covariances  : {tuple(covariances.shape)}")
        if check_pose or raw_image is not None:
            _verify_lateral_pose(heatmaps, covariances)
        if self.use_flip_tta:
            hm_flip, cov_flip = self.model(torch.flip(image_on_device, dims=[-1]))
            hm_flip_algn = _align_flipped_heatmap(hm_flip, shift_hm_px=0.75)
            hm_geom = torch.sqrt((heatmaps * hm_flip_algn).clamp_min(1e-24))
            heatmaps = hm_geom / hm_geom.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-12)
            cov_flip_np = cov_flip[0].cpu().numpy()
            cov_flip_np[..., 0, 1] = -cov_flip_np[..., 0, 1]
            cov_flip_np[..., 1, 0] = -cov_flip_np[..., 1, 0]
            per_keypoint_covariances = 0.5 * (covariances[0].cpu().numpy() + cov_flip_np)
        else:
            per_keypoint_covariances = covariances[0].cpu().numpy()

        mu_crop_space = HRNetKeypointDetector.mu_to_crop_space(soft_argmax(heatmaps))
        means = mu_crop_space[0].cpu().numpy()

        # map coordinates and covariances back to Orignal image space before running gum math
        if to_original is not None:
            means = to_original.apply_points(means)
            per_keypoint_covariances = to_original.apply_covariances(per_keypoint_covariances)

        print(f"\n[KEYPOINTS in photo pixels]  flip averaging: {'on' if self.use_flip_tta else 'off'}")
        for i, ((x, y), c) in enumerate(zip(means, per_keypoint_covariances)):
            print(f"  {i:>2}  x={x:8.1f}  y={y:8.1f}  sigma_x={c[0, 0] ** 0.5:5.2f}  sigma_y={c[1, 1] ** 0.5:5.2f}")

        flat_keypoints = means.reshape(-1)
        block_covariance = assemble_block_covariance(per_keypoint_covariances)

        results: list[CriterionResult] = []
        # evaluate each morphometric criterion and propagate uncertainty
        for criterion_key, measurement_fn in MORPHOMETRIC_FUNCTIONS.items():
            jacobian = numerical_jacobian(measurement_fn, flat_keypoints)
            measurement = measurement_fn(flat_keypoints)

            u_c = combined_uncertainty(jacobian, block_covariance)
            uncertainty = expanded_uncertainty(u_c) * self.uncertainty_scales.get(criterion_key, 1.0)

            threshold = CRITERION_THRESHOLDS[criterion_key]
            tsi = compute_tsi(measurement, threshold, jacobian)

            sigma_hat = predicted_keypoint_sigma(jacobian, per_keypoint_covariances) * self.tsi_scales.get(criterion_key, 1.0)

            results.append(evaluate_criterion(criterion_key, measurement, threshold, uncertainty, tsi, sigma_hat))
            
            print(f"\n[CRITERION] {criterion_key}")
            print(f"  measurement : {measurement:.3f} +/- {uncertainty:.3f}   (u_c = {u_c:.4f})")
            print(f"  threshold   : {threshold}")
            print(f"  TSI         : {tsi:.2f} px")
            print(f"  sigma_hat   : {sigma_hat:.2f} px")
            print(f"  decision    : {results[-1].decision}")

        return PipelineOutput(criteria=results, keypoints=means, covariances=per_keypoint_covariances)