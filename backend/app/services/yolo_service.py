"""
YOLOService — charge best.pt une seule fois au démarrage (singleton).
Toutes les requêtes /predict partagent la même instance du modèle.
"""

import time
from pathlib import Path

from ultralytics import YOLO

from app.core.config import settings

CLASS_NAMES = ["0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"]


class YOLOService:
    _model = None   # instance partagée

    @classmethod
    def load(cls):
        """Charge le modèle si ce n'est pas déjà fait."""
        if cls._model is None:
            model_path = Path(settings.MODEL_PATH)
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Modele introuvable : {model_path}\n"
                    "Lance d'abord training/train.py"
                )
            cls._model = YOLO(str(model_path))
        return cls._model

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._model is not None

    @classmethod
    def predict(cls, image_path: str) -> dict:
        """
        Prédit le type d'engrais sur une image.

        Returns:
            {
                "fertilizer_type": str | None,
                "confidence"     : float,
                "bbox"           : [x1, y1, x2, y2] | None,
                "processing_ms"  : float,
            }
        """
        model = cls.load()

        t0      = time.perf_counter()
        results = model.predict(
            source=image_path,
            imgsz=640,
            device="cpu",
            conf=settings.CONFIDENCE_THRESHOLD,
            verbose=False,
        )
        processing_ms = (time.perf_counter() - t0) * 1000

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return {
                "fertilizer_type": None,
                "confidence"     : 0.0,
                "bbox"           : None,
                "processing_ms"  : round(processing_ms, 1),
            }

        boxes    = result.boxes
        best_idx = boxes.conf.argmax().item()
        conf     = float(boxes.conf[best_idx])
        cls_id   = int(boxes.cls[best_idx])
        bbox     = boxes.xyxy[best_idx].tolist()

        return {
            "fertilizer_type": CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"classe_{cls_id}",
            "confidence"     : round(conf, 4),
            "bbox"           : [round(v, 1) for v in bbox],
            "processing_ms"  : round(processing_ms, 1),
        }
