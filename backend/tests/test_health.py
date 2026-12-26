"""
Tests du endpoint GET /health
"""


def test_health_status_ok(client):
    """L'API répond 200 avec status='ok'."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_model_loaded(client):
    """Le modèle YOLO est chargé au démarrage."""
    response = client.get("/health")
    assert response.json()["model_loaded"] is True


def test_health_has_version(client):
    """La réponse contient un champ version."""
    response = client.get("/health")
    assert "version" in response.json()
