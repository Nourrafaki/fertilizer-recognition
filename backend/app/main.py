from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.core.config import settings
from app.database.database import create_tables
from app.services.yolo_service import YOLOService
from app.api import health, predict, history

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="API de reconnaissance automatique des engrais NPK par vision par ordinateur.",
)

# CORS — autorise Creatio et le navigateur local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restreindre en prod : ["https://votre-creatio.com"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(health.router,  tags=["Santé"])
app.include_router(predict.router, tags=["Prédiction"])
app.include_router(history.router, tags=["Historique"])

# Servir les images annotées directement via HTTP
output_dir = Path(settings.OUTPUT_DIR)
output_dir.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(output_dir)), name="outputs")


@app.on_event("startup")
def startup():
    """Au démarrage : crée les tables DB et charge le modèle YOLO."""
    create_tables()
    YOLOService.load()
    print(f"\n  {settings.APP_NAME} v{settings.VERSION} demarree")
    print(f"  Modele charge : {settings.MODEL_PATH}")
    print(f"  DB            : {settings.DATABASE_URL}\n")
