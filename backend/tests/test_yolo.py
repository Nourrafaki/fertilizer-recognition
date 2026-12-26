"""
Tests du YOLOService (modèle YOLO directement, sans passer par l'API)
"""

from pathlib import Path
import pytest
from app.services.yolo_service import YOLOService


def test_model_loads_without_error():
    """Le modèle se charge sans lever d'exception."""
    model = YOLOService.load()
    assert model is not None


def test_model_is_singleton():
    """Deux appels à load() retournent la même instance."""
    m1 = YOLOService.load()
    m2 = YOLOService.load()
    assert m1 is m2


def test_is_loaded_returns_true():
    """is_loaded() est True après chargement."""
    YOLOService.load()
    assert YOLOService.is_loaded() is True


def test_predict_returns_expected_keys(real_test_image):
    """Le dict retourné contient tous les champs requis."""
    result = YOLOService.predict(real_test_image)
    assert "fertilizer_type"  in result
    assert "confidence"        in result
    assert "bbox"              in result
    assert "processing_ms"     in result


def test_predict_real_image_detects_class(real_test_image):
    """Une vraie image retourne une classe valide."""
    valid_classes = ["0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"]
    result = YOLOService.predict(real_test_image)
    assert result["fertilizer_type"] in valid_classes


def test_predict_confidence_range(real_test_image):
    """La confiance est entre 0 et 1."""
    result = YOLOService.predict(real_test_image)
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_bbox_has_4_coordinates(real_test_image):
    """La bounding box a exactement 4 coordonnées [x1, y1, x2, y2]."""
    result = YOLOService.predict(real_test_image)
    assert result["bbox"] is not None
    assert len(result["bbox"]) == 4


def test_predict_processing_time_is_positive(real_test_image):
    """Le temps d'inférence est positif."""
    result = YOLOService.predict(real_test_image)
    assert result["processing_ms"] > 0


def test_predict_missing_image_raises_error():
    """Une image inexistante lève une exception."""
    with pytest.raises(Exception):
        YOLOService.predict("/chemin/inexistant/image.jpg")
