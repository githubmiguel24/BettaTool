# main enpoint for image uplaod and running the full anlysis pipeline

from __future__ import annotations

import logging
from PIL import Image

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.api.schemas.keypoint import KeypointPrediction
from app.api.schemas.report import AssessmentReport
from app.core.db import save_report
from app.perception.detector import load_fish_detector
from app.perception.keypoints import KEYPOINT_GROUPS, KEYPOINT_SHORT_CODES
from app.perception.loader import require_trained_bundle
from app.perception.preprocess import decode_image, preprocess_cropped_image, preprocess_image
from app.core.config import settings
from app.pipeline import AssessmentPipeline, verify_betta_image
from app.reports.builder import build_report
from app.reports.labels import KEYPOINT_LABELS

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analyze", tags=["analyze"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # max 20 mb limit for upLoads


@router.post("", response_model=AssessmentReport)
async def analyze_image(file: UploadFile = File(...)) -> AssessmentReport:
    # process the single imge through our decisional pipeline
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    data = await file.read()
    print(f"\n{'=' * 60}\n[INPUT] {ascii(file.filename)}  {len(data):,} bytes")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    try:
        image = decode_image(data)
        print(f"\n[DECODED IMAGE] shape {image.shape}")
        verify_betta_image(Image.fromarray(image))  # same upright pixels the keypoint model sees
    except ValueError as exc:
        logger.warning("Upload rejected: %s", str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bundle = require_trained_bundle()  # no trained model -> 503, no results

    orig_h, orig_w = image.shape[:2]
    if settings.detector_enabled:
        detector = load_fish_detector()
        det = detector.detect_crop(image)
        print("\n[FISH DETECTION]")
        print(f"  boxes {det.num_detections}   confidence {det.confidence}   crop {det.crop_xyxy}")
        tensor, to_crop = preprocess_cropped_image(image, det.crop_xyxy)
    else:
        tensor, to_crop = preprocess_image(image)
    to_original = to_crop.inverse()

    pipeline = AssessmentPipeline(bundle.model, device=bundle.device, use_flip_tta=settings.use_flip_tta)

    try:
        # Gatekeeper already verified pil_image before running detector/HRNet; run pose OOD gate on HRNet output
        output = pipeline.analyze_detailed(tensor, raw_image=None, to_original=to_original, check_pose=True)
        
    except ValueError as exc:
        logger.warning("Upload rejected: %s", str(exc))
        raise HTTPException(status_code=400, detail=str(exc)) from exc
        
    except Exception as exc:  # noqa: BLE001 - return 500 error but dont leak tracback
        logger.exception("Pipeline failed on upload %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}") from exc

    report = build_report(image_id=file.filename or "upload", criterion_results=output.criteria)
    
    report.keypoints = [
        KeypointPrediction(
            index=i,
            name=KEYPOINT_SHORT_CODES[i],
            label=KEYPOINT_LABELS[i],
            group=KEYPOINT_GROUPS[i],
            x=float(output.keypoints[i, 0]),
            y=float(output.keypoints[i, 1]),
            sigma_x=float(output.covariances[i, 0, 0] ** 0.5),
            sigma_y=float(output.covariances[i, 1, 1] ** 0.5),
            rho=_correlation(output.covariances[i]),
        )
        for i in range(len(KEYPOINT_SHORT_CODES))
    ]
    report.image_width = int(orig_w)
    report.image_height = int(orig_h)
    report.model_trained = True

    final = report.final_assessment
    print("\n[FINAL OUTPUT]")
    for m in report.measurements:
        print(f"  {m.criterion_key:<24} {m.value:8.3f}  {m.decision}")
    print(f"  quality {final.quality}   confidence {final.confidence:.0%}\n{'=' * 60}", flush=True)

    save_report(report)
    return report


def _correlation(cov) -> float:
    # calc rho from covar and clmap to between -1 and 1
    denom = float(cov[0, 0] ** 0.5) * float(cov[1, 1] ** 0.5)
    if denom <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, float(cov[0, 1]) / denom))