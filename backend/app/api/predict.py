from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.services.image_service import validate_image, save_temp_image
from app.services.prediction_service import run_prediction

router = APIRouter()


@router.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Image de l'engrais (jpg, png...)"),
    db  : Session    = Depends(get_db),
):
    """
    Reçoit une image, lance YOLO, retourne le type d'engrais détecté.
    """
    file_bytes = await file.read()

    # Validation
    try:
        validate_image(file_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Sauvegarde temporaire
    image_path = save_temp_image(file_bytes, file.filename)

    # Prédiction + DB
    try:
        record, bbox = run_prediction(image_path, file.filename, db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur modele : {e}")

    return {
        "id"                 : record.id,
        "filename"           : record.filename,
        "type_engrais"       : record.fertilizer_type,
        "confiance"          : record.confidence,
        "bbox"               : bbox,
        "image_annotee"      : record.annotated_image_path,
        "processing_time_ms" : record.processing_time_ms,
        "prediction_date"    : record.prediction_date,
        "status"             : record.status,
    }
