"""
ÉTAPE 6 — Évaluation du modèle YOLOv8 sur le test set

Charge best.pt et évalue sur dataset/yolo/test/
Calcule et affiche :
  - mAP50, mAP50-95 globaux
  - Precision, Recall par classe
  - Confusion matrix (texte)
  - Temps d'inférence moyen
"""

import sys
import time
from pathlib import Path

from ultralytics import YOLO

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent
BEST_PT      = PROJECT_ROOT / "models" / "train" / "weights" / "best.pt"
DATA_YAML    = PROJECT_ROOT / "dataset" / "yolo" / "data.yaml"
CLASS_NAMES  = ["0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"]


def main():
    print("\n" + "=" * 57)
    print("  EVALUATION DU MODELE — TEST SET")
    print("=" * 57)

    if not BEST_PT.exists():
        print(f"  [ERREUR] best.pt introuvable : {BEST_PT}")
        print("  Lance d'abord training/train.py")
        return

    print(f"  Modele  : {BEST_PT}")
    print(f"  Dataset : {DATA_YAML}")
    print()

    model = YOLO(str(BEST_PT))

    # Evaluation sur le test set
    print("  Evaluation en cours...\n")
    results = model.val(
        data=str(DATA_YAML),
        split="test",          # utilise test/ et non valid/
        imgsz=640,
        device="cpu",
        verbose=True,
        plots=True,            # genere confusion_matrix.png
        save_json=False,
        project=str(PROJECT_ROOT / "models"),
        name="eval",
        exist_ok=True,
    )

    # Extraction des metriques
    mp   = results.box.mp    # mean precision
    mr   = results.box.mr    # mean recall
    map50    = results.box.map50
    map5095  = results.box.map

    print("\n" + "=" * 57)
    print("  RESULTATS GLOBAUX")
    print("=" * 57)
    print(f"  Precision moyenne  : {mp:.4f}  ({mp*100:.1f}%)")
    print(f"  Recall moyen       : {mr:.4f}  ({mr*100:.1f}%)")
    print(f"  mAP50              : {map50:.4f}  ({map50*100:.1f}%)")
    print(f"  mAP50-95           : {map5095:.4f}  ({map5095*100:.1f}%)")

    # Resultats par classe
    print("\n  Resultats par classe :")
    print(f"  {'Classe':<14} {'Precision':>10} {'Recall':>8} {'mAP50':>8}")
    print(f"  {'-'*44}")

    ap_per_cls = results.box.ap50       # mAP50 par classe
    p_per_cls  = results.box.p          # precision par classe
    r_per_cls  = results.box.r          # recall par classe

    for i, cls_name in enumerate(CLASS_NAMES):
        if i < len(ap_per_cls):
            p   = p_per_cls[i] if i < len(p_per_cls) else 0
            r   = r_per_cls[i] if i < len(r_per_cls) else 0
            ap  = ap_per_cls[i]
            flag = " <-- attention" if ap < 0.8 else ""
            print(f"  {cls_name:<14} {p:>10.4f} {r:>8.4f} {ap:>8.4f}{flag}")

    # Temps d'inference
    speed = results.speed
    print(f"\n  Vitesse d'inference :")
    print(f"    Preprocess : {speed['preprocess']:.1f} ms")
    print(f"    Inference  : {speed['inference']:.1f} ms")
    print(f"    Postprocess: {speed['postprocess']:.1f} ms")
    total_ms = sum(speed.values())
    print(f"    TOTAL      : {total_ms:.1f} ms / image")

    # Interpretation
    print("\n  Interpretation :")
    if map50 >= 0.95:
        print("  Excellent — modele pret pour la production")
    elif map50 >= 0.85:
        print("  Bon — quelques ameliorations possibles (plus de donnees)")
    elif map50 >= 0.70:
        print("  Acceptable — augmentation de donnees recommandee")
    else:
        print("  Insuffisant — revoir les annotations ou augmenter le dataset")

    eval_dir = PROJECT_ROOT / "models" / "eval"
    print(f"\n  Graphiques sauvegardes dans : {eval_dir}")
    print("=" * 57 + "\n")


if __name__ == "__main__":
    main()
