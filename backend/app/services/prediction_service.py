"""
PredictionService — orchestre YOLO + annotation + persistance DB.
"""

from pathlib import Path

from sqlalchemy.orm import Session

from app.models.prediction import Prediction
from app.services.yolo_service import YOLOService
from app.services.image_service import annotate_image


def run_prediction(image_path: Path, filename: str, db: Session) -> Prediction:
    """
    Pipeline complet :
      1. Prédiction YOLO
      2. Annotation de l'image (si détection)
      3. Enregistrement en DB
    """
    yolo_result = YOLOService.predict(str(image_path))

    annotated_path = None
    status = "success"

    if yolo_result["fertilizer_type"] is None:
        fertilizer_type = "inconnu"
        status = "no_detection"
    else:
        fertilizer_type = yolo_result["fertilizer_type"]
        try:
            annotated_path = annotate_image(
                image_path,
                yolo_result["bbox"],
                fertilizer_type,
                yolo_result["confidence"],
            )
        except Exception:
            pass   # annotation optionnelle — pas bloquante

    record = Prediction(
        filename             = filename,
        fertilizer_type      = fertilizer_type,
        confidence           = yolo_result["confidence"],
        original_image_path  = str(image_path),
        annotated_image_path = str(annotated_path) if annotated_path else None,
        processing_time_ms   = yolo_result["processing_ms"],
        status               = status,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record, yolo_result.get("bbox")
