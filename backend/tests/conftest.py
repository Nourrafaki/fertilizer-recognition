"""
conftest.py — configuration partagée entre tous les tests.

Crée :
  - Un client HTTP de test (TestClient FastAPI)
  - Une base de données SQLite en mémoire isolée (ne touche pas fertilizer.db)
  - Une vraie image JPEG de test (1x1 pixel)
  - Une image invalide (texte brut)
"""

import io
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database.database import Base, get_db

# ─── Base de données isolée pour les tests ───────────────────────────────────
# StaticPool : toutes les connexions partagent le même handle
# → la DB en mémoire persiste pendant toute la session de tests
test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

# Créer les tables immédiatement (avant tout fixture)
Base.metadata.create_all(bind=test_engine)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


# Remplace la DB de production par la DB de test
app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(scope="session")
def client():
    """Client HTTP partagé par tous les tests."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def valid_image_bytes():
    """Image JPEG valide (1×1 pixel rouge)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(255, 0, 0)).save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


@pytest.fixture
def real_test_image():
    """Vraie image du test set (pour tester la prédiction YOLO réelle)."""
    from pathlib import Path
    test_dir = Path(__file__).parent.parent.parent / "dataset" / "yolo" / "test" / "images"
    images   = list(test_dir.glob("*.jpg"))
    assert images, "Aucune image dans dataset/yolo/test/images/"
    return str(images[0])


@pytest.fixture
def invalid_file_bytes():
    """Fichier texte déguisé en image (corrompu)."""
    return b"ceci n'est pas une image"
