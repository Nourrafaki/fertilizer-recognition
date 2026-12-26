"""
ÉTAPE 7 — Inférence : prédiction sur une image

Usage :
  python inference/predict.py <chemin_image>
  python inference/predict.py  (teste sur une image du test set)

Retourne un JSON :
  {
    "type_engrais"      : "13-3-13",
    "confiance"         : 0.98,
    "bbox"              : [x1, y1, x2, y2],
    "image_annotee"     : "inference/outputs/nom_image_annotee.jpg",
    "processing_time_ms": 59.1
  }
"""

import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent
BEST_PT      = PROJECT_ROOT / "models" / "train" / "weights" / "best.pt"
OUTPUT_DIR   = PROJECT_ROOT / "inference" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"]

# Couleur par classe (RGB)
CLASS_COLORS = {
    "0-0-7"   : (255, 100, 100),
    "13-3-13" : (100, 200, 100),
    "18-0-9"  : (100, 100, 255),
    "18-24-12": (255, 200, 50),
    "19-0-7"  : (200, 100, 255),
    "26-2-11" : (50, 220, 220),
}


# ─── Chargement du modèle (une seule fois) ────────────────────────────────────
def load_model():
    if not BEST_PT.exists():
        raise FileNotFoundError(
            f"best.pt introuvable : {BEST_PT}\n"
            "Lance d'abord training/train.py"
        )
    return YOLO(str(BEST_PT))


# ─── Annotation de l'image ────────────────────────────────────────────────────
def draw_prediction(image_path, bbox, class_name, confidence, output_path):
    """
    Dessine la bounding box et le label sur l'image.
    bbox = [x1, y1, x2, y2] en pixels
    """
    img   = Image.open(image_path).convert("RGB")
    draw  = ImageDraw.Draw(img)
    color = CLASS_COLORS.get(class_name, (255, 255, 0))

    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Bounding box (épaisseur 4px)
    for t in range(4):
        draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

    # Label avec fond coloré
    label = f"{class_name}  {confidence*100:.1f}%"
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except Exception:
        font = ImageFont.load_default()

    bbox_text = draw.textbbox((x1, y1 - 40), label, font=font)
    draw.rectangle(bbox_text, fill=color)
    draw.text((x1, y1 - 40), label, fill="white", font=font)

    img.save(output_path)
    return output_path


# ─── Prédiction principale ────────────────────────────────────────────────────
def predict(image_path: str, model=None) -> dict:
    """
    Prédit le type d'engrais sur une image.

    Args:
        image_path : chemin vers l'image (.jpg, .png, ...)
        model      : instance YOLO déjà chargée (optionnel)

    Returns:
        dict avec type_engrais, confiance, bbox, image_annotee, processing_time_ms
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    if model is None:
        model = load_model()

    # Mesure du temps total
    t_start = time.perf_counter()

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        device="cpu",
        conf=0.25,      # seuil de confiance minimum
        verbose=False,
    )

    t_end = time.perf_counter()
    processing_ms = (t_end - t_start) * 1000

    result = results[0]  # une seule image

    # Pas de détection
    if result.boxes is None or len(result.boxes) == 0:
        return {
            "type_engrais"      : None,
            "confiance"         : 0.0,
            "bbox"              : None,
            "image_annotee"     : None,
            "processing_time_ms": round(processing_ms, 1),
            "message"           : "Aucun engrais detecte",
        }

    # Prendre la détection avec la confiance la plus haute
    boxes      = result.boxes
    best_idx   = boxes.conf.argmax().item()
    conf       = float(boxes.conf[best_idx])
    cls_id     = int(boxes.cls[best_idx])
    class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"classe_{cls_id}"
    bbox_xyxy  = boxes.xyxy[best_idx].tolist()   # [x1, y1, x2, y2] en pixels

    # Génération de l'image annotée
    output_name = image_path.stem + "_predicted" + image_path.suffix
    output_path = OUTPUT_DIR / output_name
    draw_prediction(image_path, bbox_xyxy, class_name, conf, output_path)

    return {
        "type_engrais"      : class_name,
        "confiance"         : round(conf, 4),
        "bbox"              : [round(v, 1) for v in bbox_xyxy],
        "image_annotee"     : str(output_path),
        "processing_time_ms": round(processing_ms, 1),
    }


# ─── Point d'entrée ───────────────────────────────────────────────────────────
def main():
    # Image passée en argument ou image de test par défaut
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Prendre la première image du test set
        test_images = list(
            (PROJECT_ROOT / "dataset" / "yolo" / "test" / "images").glob("*.jpg")
        )
        if not test_images:
            print("[ERREUR] Aucune image trouvee dans dataset/yolo/test/images/")
            sys.exit(1)
        image_path = str(test_images[0])
        print(f"  Aucune image specifiee — utilisation de : {Path(image_path).name}\n")

    print("\n" + "=" * 57)
    print("  INFERENCE FERTILIZER")
    print("=" * 57)
    print(f"  Image : {image_path}\n")

    model  = load_model()
    result = predict(image_path, model)

    print("  RESULTAT :")
    print(json.dumps(result, indent=4, ensure_ascii=False))

    if result["type_engrais"]:
        print(f"\n  Type d'engrais : {result['type_engrais']}")
        print(f"  Confiance      : {result['confiance']*100:.1f}%")
        print(f"  Temps          : {result['processing_time_ms']} ms")
        print(f"  Image annotee  : {result['image_annotee']}")

    print("=" * 57 + "\n")


if __name__ == "__main__":
    main()
