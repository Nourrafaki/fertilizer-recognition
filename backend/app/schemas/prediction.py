from datetime import datetime
from typing import Optional, List

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    """Réponse d'une prédiction réussie."""
    id                   : int
    filename             : str
    fertilizer_type      : str
    confidence           : float
    bbox                 : Optional[List[float]] = None
    annotated_image_path : Optional[str] = None
    processing_time_ms   : Optional[float] = None
    prediction_date      : datetime
    status               : str

    class Config:
        from_attributes = True


class PredictionCreate(BaseModel):
    filename             : str
    fertilizer_type      : str
    confidence           : float
    original_image_path  : Optional[str] = None
    annotated_image_path : Optional[str] = None
    processing_time_ms   : Optional[float] = None
    status               : str = "success"


class StatisticsResponse(BaseModel):
    total_predictions    : int
    success_count        : int
    error_count          : int
    avg_confidence       : float
    avg_processing_ms    : float
    class_distribution   : dict
