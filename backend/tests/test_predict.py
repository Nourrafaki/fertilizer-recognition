"""
Tests du endpoint POST /predict
"""

import io


def test_predict_valid_image_returns_200(client, valid_image_bytes):
    """Une image JPEG valide retourne 200."""
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200


def test_predict_response_has_required_fields(client, valid_image_bytes):
    """La réponse contient tous les champs attendus."""
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
    )
    data = response.json()
    assert "id"                  in data
    assert "type_engrais"        in data
    assert "confiance"           in data
    assert "processing_time_ms"  in data
    assert "status"              in data
    assert "prediction_date"     in data


def test_predict_confidence_between_0_and_1(client, valid_image_bytes):
    """La confiance est toujours entre 0 et 1."""
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
    )
    conf = response.json()["confiance"]
    assert 0.0 <= conf <= 1.0


def test_predict_invalid_extension_returns_400(client):
    """Un fichier PDF retourne une erreur 400."""
    response = client.post(
        "/predict",
        files={"file": ("document.pdf", b"faux pdf", "application/pdf")},
    )
    assert response.status_code == 400
    assert "extension" in response.json()["detail"].lower()


def test_predict_corrupted_file_returns_400(client, invalid_file_bytes):
    """Un fichier corrompu retourne une erreur 400."""
    response = client.post(
        "/predict",
        files={"file": ("image.jpg", invalid_file_bytes, "image/jpeg")},
    )
    assert response.status_code == 400


def test_predict_no_file_returns_422(client):
    """Sans fichier, FastAPI retourne 422 (validation error)."""
    response = client.post("/predict")
    assert response.status_code == 422


def test_predict_real_image_detects_fertilizer(client, real_test_image):
    """Une vraie image du test set donne une détection."""
    with open(real_test_image, "rb") as f:
        image_bytes = f.read()

    response = client.post(
        "/predict",
        files={"file": ("fertilizer.jpg", image_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["type_engrais"] in [
        "0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"
    ]
    assert data["confiance"] >= 0.5


def test_predict_saves_to_history(client, valid_image_bytes):
    """Chaque prédiction est enregistrée dans l'historique."""
    # Compter avant
    before = len(client.get("/history").json())

    client.post(
        "/predict",
        files={"file": ("test.jpg", valid_image_bytes, "image/jpeg")},
    )

    # Compter après
    after = len(client.get("/history").json())
    assert after == before + 1


def test_predict_large_file_returns_400(client):
    """Un fichier trop volumineux (>10 MB) retourne 400."""
    big_data = b"0" * (11 * 1024 * 1024)  # 11 MB
    response = client.post(
        "/predict",
        files={"file": ("big.jpg", big_data, "image/jpeg")},
    )
    assert response.status_code == 400
