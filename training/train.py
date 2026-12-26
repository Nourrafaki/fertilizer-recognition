"""
ÉTAPE 5 — Entraînement YOLOv8 sur le dataset Fertilizer

Paramètres choisis pour un petit dataset (67 images) sans GPU :
  - Modèle   : YOLOv8n (Nano) — le plus rapide, convenable pour 6 classes bien distinctes
  - epochs   : 50  — suffisant avec transfer learning, évite l'overfitting
  - batch    : 8   — petit dataset → petit batch
  - imgsz    : 640 — standard YOLO
  - patience : 15  — early stopping si le modèle ne s'améliore plus
  - device   : cpu — pas de GPU détecté

Pourquoi YOLOv8n sur CPU et pas YOLOv8s ?
  YOLOv8s sur CPU avec 67 images = ~2-3h d'entraînement.
  YOLOv8n = ~20-30 min, performances similaires sur un dataset aussi petit.
  On peut passer à 's' si on a un GPU ou plus de données.

Sortie :
  models/train/weights/best.pt   <- meilleur modèle
  models/train/weights/last.pt   <- dernier checkpoint
  models/train/results.png       <- courbes de loss
  models/train/confusion_matrix.png
"""

import sys
from pathlib import Path

from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ─── Chemins ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_YAML    = PROJECT_ROOT / "dataset" / "yolo" / "data.yaml"
MODELS_DIR   = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ─── Paramètres d'entraînement ────────────────────────────────────────────────
PARAMS = {
    "data"      : str(DATA_YAML),
    "epochs"    : 50,
    "batch"     : 8,
    "imgsz"     : 640,
    "patience"  : 15,          # early stopping
    "device"    : "cpu",
    "project"   : str(MODELS_DIR),
    "name"      : "train",
    "exist_ok"  : True,        # écrase si déjà présent
    "pretrained": True,        # transfer learning depuis COCO
    "optimizer" : "Adam",
    "lr0"       : 0.001,       # learning rate initial
    "augment"   : True,        # augmentations intégrées YOLO
    "cache"     : False,       # pas de cache RAM (évite surcharge mémoire)
    "verbose"   : True,
}


def main():
    print("\n" + "=" * 57)
    print("  ENTRAINEMENT YOLOV8n — FERTILIZER")
    print("=" * 57)
    print(f"  Dataset  : {DATA_YAML}")
    print(f"  Sortie   : {MODELS_DIR / 'train'}")
    print(f"  Epochs   : {PARAMS['epochs']}  (early stopping à {PARAMS['patience']})")
    print(f"  Device   : {PARAMS['device']}")
    print("=" * 57 + "\n")

    # Chargement du modèle pré-entraîné (téléchargé automatiquement si absent)
    print("  Chargement de yolov8n.pt (poids pré-entrainés COCO) ...")
    model = YOLO("yolov8n.pt")

    # Lancement de l'entraînement
    print("  Debut de l'entrainement...\n")
    results = model.train(**PARAMS)

    # Résumé
    best_path = MODELS_DIR / "train" / "weights" / "best.pt"
    print("\n" + "=" * 57)
    print("  ENTRAINEMENT TERMINE")
    print(f"  Meilleur modele : {best_path}")
    print(f"  Existe          : {best_path.exists()}")
    print("=" * 57 + "\n")

    return results


if __name__ == "__main__":
    main()
