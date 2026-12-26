from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.models.prediction import Prediction
from app.schemas.prediction import PredictionResponse, StatisticsResponse

router = APIRouter()


@router.get("/history", response_model=List[PredictionResponse])
def get_history(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    """Retourne les N dernières prédictions (pagination : skip/limit)."""
    return (
        db.query(Prediction)
        .order_by(Prediction.prediction_date.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@router.get("/history/{prediction_id}", response_model=PredictionResponse)
def get_prediction(prediction_id: int, db: Session = Depends(get_db)):
    """Retourne une prédiction par son ID."""
    record = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Prédiction {prediction_id} introuvable")
    return record


@router.delete("/history/{prediction_id}")
def delete_prediction(prediction_id: int, db: Session = Depends(get_db)):
    """Supprime une prédiction."""
    record = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Prédiction {prediction_id} introuvable")
    db.delete(record)
    db.commit()
    return {"message": f"Prédiction {prediction_id} supprimée"}


@router.get("/statistics", response_model=StatisticsResponse)
def get_statistics(db: Session = Depends(get_db)):
    """Statistiques globales sur toutes les prédictions."""
    total   = db.query(func.count(Prediction.id)).scalar() or 0
    success = db.query(func.count(Prediction.id)).filter(Prediction.status == "success").scalar() or 0
    errors  = total - success

    avg_conf = db.query(func.avg(Prediction.confidence)).scalar() or 0.0
    avg_ms   = db.query(func.avg(Prediction.processing_time_ms)).scalar() or 0.0

    # Distribution par classe
    rows = (
        db.query(Prediction.fertilizer_type, func.count(Prediction.id))
        .group_by(Prediction.fertilizer_type)
        .all()
    )
    distribution = {row[0]: row[1] for row in rows}

    return StatisticsResponse(
        total_predictions  = total,
        success_count      = success,
        error_count        = errors,
        avg_confidence     = round(float(avg_conf), 4),
        avg_processing_ms  = round(float(avg_ms), 1),
        class_distribution = distribution,
    )
