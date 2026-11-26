"""Consolidated calibration, cross-fitting, gating evaluation, and reporting utilities."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.analytical.main_analytical import (
    assemble_block_covariance,
    combined_uncertainty,
    compute_tsi,
    numerical_jacobian,
    predicted_keypoint_sigma,
)
from app.analytical.morphometrics import MORPHOMETRIC_FUNCTIONS
from app.decisional.ibc_standards import CRITERION_THRESHOLDS
from app.decisional.rule_engine import classify
from training.metrics.localization import pck_at_alpha
from training.mfld_full_comparison import criterion_keypoints

REQUIRED: dict[str, tuple[int, ...]] = {
    "caudal-spread-angle": (5, 6, 7, 8, 9),
    "dorsal-body-ratio": (0, 2, 3, 4, 5, 6),
    "anal-body-ratio": (0, 5, 6, 10, 11, 12),
    "caudal-body-ratio": (0, 5, 6, 9),
    "anal-length-width-ratio": (10, 11, 12),
}
RATIO_NAMES = ("dorsal-body-ratio", "anal-body-ratio", "caudal-body-ratio", "anal-length-width-ratio")
FIN = (4, 7, 8, 9, 12)


def rows_for(data: dict[str, np.ndarray], key: str) -> list[dict[str, Any]]:
    """Build per-annotation measurement, expanded GUM uncertainty, sigma_hat, and TSI rows."""
    fn = MORPHOMETRIC_FUNCTIONS[key]
    rows: list[dict[str, Any]] = []
    for i, (mu, cov, gt, mask) in enumerate(zip(data["pred_mu"], data["pred_cov"], data["gt"], data["vis_mask"])):
        if not all(mask[j] > 0 for j in REQUIRED[key]):
            continue
        x, target = mu.astype(float).reshape(-1), gt.astype(float).reshape(-1)
        estimate, truth = float(fn(x)), float(fn(target))
        jac = numerical_jacobian(fn, x)
        u = combined_uncertainty(jac, assemble_block_covariance(cov.astype(float)))
        expanded = 2.0 * u
        tsi = compute_tsi(estimate, CRITERION_THRESHOLDS[key], jac)
        norm = float(np.linalg.norm(jac))
        sigma = u / norm if norm >= 1e-12 else 0.0
        if not (np.isfinite(estimate) and np.isfinite(truth) and np.isfinite(expanded) and np.isfinite(sigma) and not math.isnan(tsi)):
            continue
        rows.append(
            {"id": str(data["image_ids"][i]), "true": truth, "estimate": estimate, "u2": expanded, "tsi": tsi, "sigma": sigma}
        )
    return rows


def fit_scale(rows: list[dict[str, Any]], level: float = 0.95) -> tuple[float, int]:
    """Fit conformal image-grouped multiplicative scale factor at requested coverage level."""
    grouped: dict[str, float] = {}
    for r in rows:
        ratio = abs(r["true"] - r["estimate"]) / max(r["u2"], 1e-12)
        grouped[r["id"]] = max(grouped.get(r["id"], 0.0), ratio)
    scores = np.sort(np.asarray(list(grouped.values())))
    rank = math.ceil((len(scores) + 1) * level)
    if not len(scores) or rank > len(scores):
        raise ValueError("Too few independent image groups for requested calibration")
    return float(scores[rank - 1]), len(scores)


def score(rows: list[dict[str, Any]], key: str, scale: float) -> dict[str, Any]:
    """Evaluate empirical coverage, deferrals, and pass/fault decisions for a single criterion."""
    covered = [abs(r["true"] - r["estimate"]) <= scale * r["u2"] for r in rows]
    cm: Counter[str] = Counter()
    actual_counts: Counter[str] = Counter()
    deferred = 0
    for r in rows:
        a, p = classify(key, r["true"]), classify(key, r["estimate"])
        actual_counts["unclassified" if a == "Unclassified" else "pass" if a in ("Pass", "Ideal") else "fault"] += 1
        if not scale * r["sigma"] < r["tsi"]:
            deferred += 1
        elif a == "Unclassified" or p == "Unclassified":
            cm["unclassified"] += 1
        else:
            a_lbl = "pass" if a in ("Pass", "Ideal") else "fault"
            p_lbl = "pass" if p in ("Pass", "Ideal") else "fault"
            cm[f"actual_{a_lbl}_pred_{p_lbl}"] += 1
    by_image: dict[str, bool] = {}
    for r, ok in zip(rows, covered):
        by_image[r["id"]] = by_image.get(r["id"], True) and ok
    return {
        "n_annotations": len(rows),
        "n_images": len(by_image),
        "measurement_covered": int(sum(covered)),
        "measurement_coverage": float(np.mean(covered)) if covered else None,
        "image_all_annotations_coverage": float(np.mean(list(by_image.values()))) if by_image else None,
        "deferred": deferred,
        "actual_counts": dict(actual_counts),
        "decisions": dict(cm),
    }


def crossfit(data: dict[str, np.ndarray], group_file: str | Path, existing: dict[str, float]) -> dict[str, Any]:
    """Fit per-criterion validation uncertainty scales using 5-fold image-grouped cross-fitting."""
    groups: dict[str, str] = {}
    with open(group_file, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            groups[str(row["image_id"])] = row["group_id"]
    group_of = {str(i): groups.get(str(i), "image_" + str(i)) for i in data["image_ids"]}
    if len(group_of) != len(data["image_ids"]):
        raise ValueError("Duplicate validation image ids")
    unique = np.random.default_rng(42).permutation(sorted(set(group_of.values())))
    assignment = {name: i % 5 for i, name in enumerate(unique)}
    factors: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    for name in REQUIRED:
        rows = rows_for(data, name)
        if name in ("caudal-spread-angle", "caudal-body-ratio"):
            factors[name] = float(existing[name])
            diagnostics[name] = {"fixed": True, "n": len(rows)}
            continue
        fold_factors = []
        covered = 0
        n = 0
        for fold in range(5):
            fit = [dict(r, id=group_of[r["id"]]) for r in rows if assignment[group_of[r["id"]]] != fold]
            held = [r for r in rows if assignment[group_of[r["id"]]] == fold]
            scale, _ = fit_scale(fit)
            fold_factors.append(scale)
            covered += sum(abs(r["true"] - r["estimate"]) <= scale * r["u2"] for r in held)
            n += len(held)
        full = [dict(r, id=group_of[r["id"]]) for r in rows]
        factors[name], n_groups = fit_scale(full)
        diagnostics[name] = {
            "fixed": False,
            "fold_factors": fold_factors,
            "held_coverage": covered / n if n else None,
            "n_held": n,
            "calibration_groups": n_groups,
            "full_validation_factor": factors[name],
        }
    return {
        "factors": factors,
        "criteria": diagnostics,
        "n_groups": len(unique),
        "note": "Cross-fitted validation reused during development; no independent coverage guarantee.",
    }


def gate_grid(data: dict[str, np.ndarray], factors: dict[str, float]) -> dict[str, Any]:
    """Compute TSI-gated confusion-matrix accuracy and coverage across threshold multipliers."""
    collected: dict[str, list[dict[str, float]]] = {}
    for name, fn in MORPHOMETRIC_FUNCTIONS.items():
        collected[name] = []
        inds = criterion_keypoints(fn)
        for i in np.flatnonzero(data["vis_mask"][:, inds].astype(bool).all(axis=1)):
            x = data["pred_mu"][i].reshape(-1)
            estimate = float(fn(x))
            truth = float(fn(data["gt"][i].reshape(-1)))
            jac = numerical_jacobian(fn, x)
            sigma = predicted_keypoint_sigma(jac, data["pred_cov"][i])
            tsi = compute_tsi(estimate, CRITERION_THRESHOLDS[name], jac)
            if not all(np.isfinite(v) for v in (estimate, truth, sigma)) or np.isnan(tsi):
                raise ValueError("Invalid gate value")
            collected[name].append({"true": truth, "estimate": estimate, "sigma": sigma, "tsi": tsi})

    out: dict[str, Any] = {}
    for mult in (1.5, 1.0, 0.75, 0.5):
        pooled: dict[str, Any] = {"total": 0, "decided": 0, "fault_called_pass": 0, "pass_called_fault": 0}
        criteria: dict[str, Any] = {}
        for name, rs in collected.items():
            factor = factors[name] * (1.0 if name in ("caudal-spread-angle", "caudal-body-ratio") else mult)
            decided = [r for r in rs if factor * r["sigma"] < r["tsi"]]
            fn_cnt = sum((classify(name, r["true"]) not in ("Pass", "Ideal")) and (classify(name, r["estimate"]) in ("Pass", "Ideal")) for r in decided)
            fp_cnt = sum((classify(name, r["true"]) in ("Pass", "Ideal")) and (classify(name, r["estimate"]) not in ("Pass", "Ideal")) for r in decided)
            row = {
                "total": len(rs),
                "decided": len(decided),
                "deferred": len(rs) - len(decided),
                "fault_called_pass": fn_cnt,
                "pass_called_fault": fp_cnt,
                "errors": fn_cnt + fp_cnt,
                "coverage": len(decided) / len(rs) if rs else None,
                "accuracy_decided": 1.0 - (fn_cnt + fp_cnt) / len(decided) if decided else None,
            }
            criteria[name] = row
            for k in pooled:
                pooled[k] += row[k]
        pooled["errors"] = pooled["fault_called_pass"] + pooled["pass_called_fault"]
        pooled["coverage"] = pooled["decided"] / pooled["total"] if pooled["total"] else None
        pooled["accuracy_decided"] = 1.0 - pooled["errors"] / pooled["decided"] if pooled["decided"] else None
        out[str(mult)] = {"pooled": pooled, "criteria": criteria}
    return out


def training_scales(annotations: str | Path, split_file: str | Path) -> tuple[list[float], list[int]]:
    """Compute robust IQR ratio normalization scales on the training split only."""
    ids = set(map(str, json.loads(Path(split_file).read_text(encoding="utf-8"))))
    coco = json.loads(Path(annotations).read_text(encoding="utf-8"))
    values: list[list[float]] = [[] for _ in RATIO_NAMES]
    for ann in coco["annotations"]:
        if str(ann["image_id"]) not in ids:
            continue
        raw = np.asarray(ann["keypoints"], dtype=np.float32).reshape(13, 3)
        pts = raw[:, :2]
        mid_ped = (pts[5] + pts[6]) * 0.5
        body_len = float(np.linalg.norm(pts[0] - mid_ped))
        anal_w = float(np.linalg.norm(pts[10] - pts[11]))
        dens = (body_len, body_len, body_len, anal_w)
        flat = pts.astype(float).reshape(-1)
        for k, name in enumerate(RATIO_NAMES):
            req = REQUIRED[name]
            if (raw[list(req), 2] > 0).all() and dens[k] >= 1.0:
                val = float(MORPHOMETRIC_FUNCTIONS[name](flat))
                if math.isfinite(val):
                    values[k].append(val)
    if any(len(v) < 10 for v in values):
        raise ValueError("Insufficient training-only ratios for robust scaling")
    scales = [max(0.05, float(np.percentile(v, 75) - np.percentile(v, 25))) for v in values]
    return scales, list(map(len, values))


def report(prediction: dict[str, np.ndarray], scales: list[float]) -> dict[str, Any]:
    """Compute localization RMSE/PCK@0.05 and forced 4-ratio classification metrics."""
    gt, pred, vis = prediction["gt"], prediction["pred_mu"], prediction["vis_mask"].astype(bool)
    errors = np.linalg.norm(pred - gt, axis=-1)
    fin = vis.copy()
    fin[:, [k for k in range(13) if k not in FIN]] = False
    per: dict[str, Any] = {}
    counts = np.zeros(4, dtype=int)
    normalized_mae: list[float] = []
    for k, name in enumerate(RATIO_NAMES):
        required = REQUIRED[name]
        fn = MORPHOMETRIC_FUNCTIONS[name]
        keep = vis[:, list(required)].all(axis=1)
        truth_values = np.array([fn(x.reshape(-1)) for x in gt[keep]])
        pred_values = np.array([fn(x.reshape(-1)) for x in pred[keep]])
        truth = np.array([classify(name, v) == "Fault" for v in truth_values])
        proposed = np.array([classify(name, v) == "Fault" for v in pred_values])
        tp = int((truth & proposed).sum())
        fp = int((~truth & proposed).sum())
        fn_count = int((truth & ~proposed).sum())
        tn = int((~truth & ~proposed).sum())
        counts += [tp, fp, fn_count, tn]
        denom = 2 * tp + fp + fn_count
        mae = float(np.abs(pred_values - truth_values).mean())
        normalized_mae.append(mae / scales[k])
        per[name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn_count,
            "tn": tn,
            "n_fault": int(truth.sum()),
            "n_pass": int((~truth).sum()),
            "f1": 2 * tp / denom if denom else None,
            "measurement_mae": mae,
        }
    if any(v["f1"] is None for v in per.values()):
        raise ValueError("Cannot compute macro F1 when a criterion is undefined")
    tp, fp, fn_count, tn = map(int, counts)
    return {
        "macro_f1": float(np.mean([v["f1"] for v in per.values()])),
        "ratio_recall": tp / (tp + fn_count) if tp + fn_count else None,
        "ratio_pooled_f1": 2 * tp / (2 * tp + fp + fn_count) if 2 * tp + fp + fn_count else None,
        "normalized_measurement_mae": float(np.mean(normalized_mae)),
        "overall_rmse_px": float(np.sqrt(np.mean(errors[vis] ** 2))),
        "fin_rmse_px": float(np.sqrt(np.mean(errors[fin] ** 2))),
        "mean_error_px": float(errors[vis].mean()),
        "median_error_px": float(np.median(errors[vis])),
        "pck_005": pck_at_alpha(pred, gt, vis, 0.05, 0, 5, 6)["pck"],
        "criteria": per,
    }
