from pathlib import Path
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


class Settings(BaseSettings):
    APP_NAME: str = "Fertilizer Recognition API"
    VERSION: str = "1.0.0"

    MODEL_PATH: str = str(PROJECT_ROOT / "models" / "train" / "weights" / "best.pt")
    OUTPUT_DIR: str = str(PROJECT_ROOT / "inference" / "outputs")

    # SQLite pour dev — remplacer par PostgreSQL en prod
    DATABASE_URL: str = f"sqlite:///{PROJECT_ROOT / 'backend' / 'fertilizer.db'}"

    CONFIDENCE_THRESHOLD: float = 0.25
    MAX_IMAGE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: list = ["jpg", "jpeg", "png", "bmp", "webp"]

    class Config:
        env_file = ".env"


settings = Settings()
