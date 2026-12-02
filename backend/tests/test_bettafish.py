"""Unit tests for fish detector, HRNet-W32 v4, Flip TTA, and calibration."""
from __future__ import annotations

import time
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.decisional.rule_engine import classify
from app.perception.detector import FishDetector, compute_padded_crop
from app.perception.hrnet import HRNetKeypointDetector
from app.perception.preprocess import preprocess_cropped_image, preprocess_image
from app.pipeline import _align_flipped_heatmap
from training.calibration import fit_scale, gate_grid, score

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_WEIGHTS = BACKEND_ROOT / "models" / "betta_detector.pt"


class TestDetectorPipeline(unittest.TestCase):
    def test_compute_padded_crop_clamps_to_image_bounds(self) -> None:
        crop = compute_padded_crop((10.0, 20.0, 110.0, 120.0), image_width=120, image_height=130, padding_frac=0.15)
        self.assertEqual(crop, (0, 5, 120, 130))

    def test_compute_padded_crop_degenerate_falls_back_to_full(self) -> None:
        crop = compute_padded_crop((50.0, 50.0, 50.0, 50.0), image_width=200, image_height=150, padding_frac=0.15)
        self.assertEqual(crop, (0, 0, 200, 150))

    def test_missing_weights_falls_back(self) -> None:
        det = FishDetector(weights_path=BACKEND_ROOT / "models" / "does_not_exist.pt", device="cpu")
        self.assertFalse(det.available)
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        res = det.detect_crop(dummy)
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.crop_xyxy, (0, 0, 320, 240))
        self.assertEqual(res.num_detections, 0)

    def test_cropped_affine_matches_manual_shift_plus_letterbox(self) -> None:
        img = np.random.default_rng(0).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        crop_xyxy = (100, 60, 500, 380)
        tensor, to_crop = preprocess_cropped_image(img, crop_xyxy, input_size=384)
        self.assertEqual(tuple(tensor.shape), (1, 3, 384, 384))

        # Verify against manual crop + preprocess_image
        x1, y1, x2, y2 = crop_xyxy
        tensor_ref, lb_ref = preprocess_image(img[y1:y2, x1:x2], input_size=384)
        self.assertTrue(np.allclose(tensor.numpy(), tensor_ref.numpy(), atol=1e-6))

        pts_384 = np.array([[192.0, 192.0], [50.0, 300.0]])
        mapped = to_crop.inverse().apply_points(pts_384)
        expected = lb_ref.inverse().apply_points(pts_384) + np.array([x1, y1], dtype=float)
        self.assertTrue(np.allclose(mapped, expected, atol=1e-5))

        cov_384 = np.array([[[4.0, 1.0], [1.0, 9.0]]])
        cov_mapped = to_crop.inverse().apply_covariances(cov_384)
        cov_expected = lb_ref.inverse().apply_covariances(cov_384)
        self.assertTrue(np.allclose(cov_mapped, cov_expected, atol=1e-5))

    def test_real_detector_inference_and_latency(self) -> None:
        if not DETECTOR_WEIGHTS.is_file():
            self.skipTest(f"Detector weights not present at {DETECTOR_WEIGHTS}")
        raw_dir = BACKEND_ROOT / "data" / "raw"
        sample_img_path = next(raw_dir.glob("*.jpg"), None)
        if sample_img_path is None:
            self.skipTest("No sample image found in backend/data/raw")
        with Image.open(sample_img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        det = FishDetector(weights_path=DETECTOR_WEIGHTS, device="cpu")
        self.assertTrue(det.available)
        t0 = time.perf_counter()
        res = det.detect_crop(rgb)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(res.used_fallback)
        self.assertGreaterEqual(res.num_detections, 1)
        self.assertGreater(res.confidence or 0.0, 0.1)
        x1, y1, x2, y2 = res.crop_xyxy
        self.assertLess(x1, x2)
        self.assertLess(y1, y2)
        self.assertLess(elapsed_ms, 5000.0)


class TestHRNetV4Modules(unittest.TestCase):
    def test_hrnet_v4_stage2_feature_and_mu_detach(self) -> None:
        model = HRNetKeypointDetector(
            backbone_source="custom",
            detach_mu_for_covariance=True,
            detach_features_for_covariance=True,
            keypoint_embedding_dim=32,
            refine_heatmap_head=True,
        )
        x = torch.randn(1, 3, 128, 128)
        hm, cov = model(x)
        self.assertEqual(hm.shape, (1, 13, 32, 32))
        self.assertEqual(cov.shape, (1, 13, 2, 2))
        cov.sum().backward()
        for p in model.backbone.parameters():
            self.assertIsNone(p.grad)
        for p in model.heatmap_head.parameters():
            self.assertIsNone(p.grad)
        self.assertIsNotNone(model.covariance_head.kp_embed.weight.grad)

    def test_align_flipped_heatmap_shape_and_normalization(self) -> None:
        hm = torch.rand(2, 13, 96, 96)
        hm = hm / hm.sum(dim=(-1, -2), keepdim=True)
        aligned = _align_flipped_heatmap(hm, shift_hm_px=0.75)
        self.assertEqual(aligned.shape, hm.shape)
        self.assertTrue(torch.isfinite(aligned).all())
        sums = aligned.sum(dim=(-1, -2))
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))


class TestCalibrationAndGating(unittest.TestCase):
    def test_conformal_rank_groups_fish_annotations_by_image(self) -> None:
        rows = [{"id": str(i), "true": float(i), "estimate": 0.0, "u2": 1.0} for i in range(20)]
        rows.append({"id": "0", "true": 25.0, "estimate": 0.0, "u2": 1.0})
        factor, n_images = fit_scale(rows)
        self.assertEqual(n_images, 20)
        self.assertEqual(factor, 25.0)

    def test_caudal_spread_bands_are_continuous(self) -> None:
        expected = {
            165.0: "Disqualify",
            165.5: "Major Fault",
            179.5: "Major Fault",
            180.0: "Ideal",
            180.5: "Slight Fault",
            194.5: "Slight Fault",
            195.0: "Major Fault",
            209.5: "Major Fault",
            210.0: "Disqualify",
        }
        for angle, label in expected.items():
            self.assertEqual(classify("caudal-spread-angle", angle), label, angle)

    def test_unclassified_angle_is_not_counted_as_a_fault(self) -> None:
        rows = [{"id": "a", "true": float("nan"), "estimate": 170.0, "u2": 20.0, "sigma": 0.0, "tsi": 1.0}]
        result = score(rows, "caudal-spread-angle", 1.0)
        self.assertEqual(result["actual_counts"], {"unclassified": 1})
        self.assertEqual(result["decisions"], {"unclassified": 1})

    def test_gate_grid_handles_missing_landmark(self) -> None:
        points = np.array(
            [
                [
                    [0.0, 0.0],
                    [2.0, 1.0],
                    [4.0, 2.0],
                    [6.0, 2.0],
                    [5.0, 4.0],
                    [8.0, 1.0],
                    [8.0, -1.0],
                    [10.0, 2.0],
                    [10.0, -2.0],
                    [11.0, 0.0],
                    [3.0, -2.0],
                    [6.0, -2.0],
                    [5.0, -4.0],
                ]
            ]
        )
        visibility = np.ones((1, 13), dtype=bool)
        visibility[0, 9] = False
        covariance = np.tile(np.eye(2)[None, None, :, :], (1, 13, 1, 1))
        data = {"gt": points, "pred_mu": points.copy(), "pred_cov": covariance, "vis_mask": visibility}
        names = (
            "caudal-spread-angle",
            "dorsal-body-ratio",
            "anal-body-ratio",
            "caudal-body-ratio",
            "anal-length-width-ratio",
        )
        factors = {k: 1.0 for k in names}
        actual = gate_grid(data, factors)["1.0"]
        self.assertEqual(actual["pooled"]["total"], 4)
        self.assertEqual(actual["pooled"]["decided"], 1)
        self.assertEqual(actual["pooled"]["errors"], 0)
        self.assertEqual(actual["criteria"]["caudal-body-ratio"]["total"], 0)
        self.assertEqual(actual["criteria"]["caudal-spread-angle"]["total"], 1)
        self.assertEqual(actual["criteria"]["caudal-spread-angle"]["decided"], 1)
        for name in ("dorsal-body-ratio", "anal-body-ratio", "anal-length-width-ratio"):
            self.assertEqual(actual["criteria"][name]["total"], 1)
            self.assertEqual(actual["criteria"][name]["deferred"], 1)


if __name__ == "__main__":
    unittest.main()
