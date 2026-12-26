from fastapi import APIRouter
from app.services.yolo_service import YOLOService

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status"      : "ok",
        "model_loaded": YOLOService.is_loaded(),
        "version"     : "1.0.0",
    }
