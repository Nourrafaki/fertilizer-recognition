"""
ÉTAPE 3 — Conversion COCO → YOLO

Transforme le dataset Fertilizer (format COCO) en format YOLO :
  - Bounding boxes COCO [x_min, y_min, w, h]  →  YOLO [cx_norm, cy_norm, w_norm, h_norm]
  - Génère un fichier .txt par image (même nom)
  - Copie les images dans la structure YOLO attendue
  - Rééquilibre le valid set si une classe y est absente
  - Génère data.yaml

Formule COCO → YOLO :
  center_x = (x_min + w/2) / img_width
  center_y = (y_min + h/2) / img_height
  w_norm   = w / img_width
  h_norm   = h / img_height

Sortie :
  dataset/yolo/
  ├── train/images/  train/labels/
  ├── valid/images/  valid/labels/
  ├── test/images/   test/labels/
  └── data.yaml
"""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml  # pip install pyyaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ─── Chemins ──────────────────────────────────────────────────────────────────
RAW_PATH  = Path(__file__).resolve().parent.parent / "dataset" / "raw"
YOLO_PATH = Path(__file__).resolve().parent.parent / "dataset" / "yolo"
SPLITS    = ["train", "valid", "test"]

# ─── Classes (ordre fixé — id YOLO = index dans cette liste) ──────────────────
# On exclut la superclasse "fertilizers" (id COCO = 0)
CLASS_NAMES = ["0-0-7", "13-3-13", "18-0-9", "18-24-12", "19-0-7", "26-2-11"]


# ─── Helpers ──────────────────────────────────────────────────────────────────
def coco_to_yolo(bbox, img_w, img_h):
    """
    Convertit [x_min, y_min, w, h] (COCO pixels)
    en        [cx_norm, cy_norm, w_norm, h_norm] (YOLO normalisé 0-1)
    """
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h


def load_coco(split):
    path = RAW_PATH / split / "_annotations.coco.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_coco_class_map(data):
    """
    Retourne un dict {coco_cat_id → yolo_class_index}.
    La superclasse (id=0) est ignorée.
    """
    mapping = {}
    for cat in data["categories"]:
        if cat["name"] in CLASS_NAMES:
            mapping[cat["id"]] = CLASS_NAMES.index(cat["name"])
    return mapping


# ─── Conversion d'un split ────────────────────────────────────────────────────
def convert_split(split, data, class_map, rebalance_pool=None):
    """
    Convertit toutes les images d'un split et retourne un pool des images
    converties, par classe (utile pour rééquilibrage).

    rebalance_pool : dict {class_name: [(img_entry, ann_entry), ...]}
                     Si fourni, on y AJOUTE les nouvelles entrées.
    """
    images_dir = YOLO_PATH / split / "images"
    labels_dir = YOLO_PATH / split / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    images_by_id = {img["id"]: img for img in data["images"]}
    anns_by_img  = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    converted = 0
    skipped   = 0
    pool      = defaultdict(list)   # classe → liste d'entrées

    for img_id, img_info in images_by_id.items():
        src_img = RAW_PATH / split / img_info["file_name"]
        dst_img = images_dir / img_info["file_name"]
        label_f = labels_dir / (Path(img_info["file_name"]).stem + ".txt")

        if not src_img.exists():
            print(f"  [SKIP] Image introuvable : {src_img.name}")
            skipped += 1
            continue

        # Copie de l'image
        shutil.copy2(src_img, dst_img)

        # Génération du fichier .txt YOLO
        lines = []
        for ann in anns_by_img[img_id]:
            yolo_cls = class_map.get(ann["category_id"])
            if yolo_cls is None:
                continue   # superclasse ignorée
            cx, cy, wn, hn = coco_to_yolo(ann["bbox"], img_info["width"], img_info["height"])
            lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")
            # Mémoriser pour éventuel rééquilibrage
            pool[CLASS_NAMES[yolo_cls]].append((img_info, ann, src_img))

        label_f.write_text("\n".join(lines), encoding="utf-8")
        converted += 1

    print(f"  {split:5s} : {converted} images converties, {skipped} sautées")
    return pool


# ─── Rééquilibrage du valid set ───────────────────────────────────────────────
def rebalance_valid(train_pool, valid_pool):
    """
    Pour chaque classe absente de valid, déplace 1 image depuis train vers valid.
    L'image est copiée (pas déplacée) pour garder le train intact.
    On ajoute l'entrée au valid JSON en mémoire — pas besoin de modifier les JSON.
    """
    print("\n  [Rééquilibrage] Vérification des classes manquantes dans 'valid'...")
    added = 0
    for cls_name in CLASS_NAMES:
        if cls_name not in valid_pool and cls_name in train_pool:
            # Prendre la première image dispo dans train
            img_info, ann, src_img = train_pool[cls_name][0]

            dst_img   = YOLO_PATH / "valid" / "images" / img_info["file_name"]
            label_src = YOLO_PATH / "train" / "labels" / (Path(img_info["file_name"]).stem + ".txt")
            label_dst = YOLO_PATH / "valid" / "labels" / (Path(img_info["file_name"]).stem + ".txt")

            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            if label_src.exists() and not label_dst.exists():
                shutil.copy2(label_src, label_dst)

            valid_pool[cls_name].append((img_info, ann, src_img))
            print(f"  [OK] Classe '{cls_name}' ajoutée à valid : {img_info['file_name']}")
            added += 1

    if added == 0:
        print("  [OK] Aucun rééquilibrage nécessaire")
    else:
        print(f"  {added} image(s) copiee(s) de train -> valid")


# ─── Génération de data.yaml ──────────────────────────────────────────────────
def generate_data_yaml():
    config = {
        "path"  : str(YOLO_PATH).replace("\\", "/"),
        "train" : "train/images",
        "val"   : "valid/images",
        "test"  : "test/images",
        "nc"    : len(CLASS_NAMES),
        "names" : CLASS_NAMES,
    }
    yaml_path = YOLO_PATH / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"\n  data.yaml généré : {yaml_path}")
    return yaml_path


# ─── Vérification finale ──────────────────────────────────────────────────────
def verify_output():
    print("\n  Vérification de la sortie YOLO :")
    for split in SPLITS:
        imgs   = list((YOLO_PATH / split / "images").glob("*.jpg"))
        labels = list((YOLO_PATH / split / "labels").glob("*.txt"))
        print(f"    {split:5s} : {len(imgs):3d} images, {len(labels):3d} labels")

        # S'assurer que chaque image a son label
        for img in imgs:
            lbl = YOLO_PATH / split / "labels" / (img.stem + ".txt")
            if not lbl.exists():
                print(f"    [ERREUR] Label manquant pour : {img.name}")


# ─── Point d'entrée ───────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 57)
    print("  CONVERSION COCO -> YOLO")
    print("=" * 57)
    print(f"  Source : {RAW_PATH}")
    print(f"  Sortie : {YOLO_PATH}\n")

    # Nettoyer la sortie précédente si elle existe
    if YOLO_PATH.exists():
        shutil.rmtree(YOLO_PATH)
        print("  Ancien dossier yolo/ supprimé\n")

    train_pool = {}
    valid_pool = {}

    for split in SPLITS:
        print(f"  Chargement {split}/_annotations.coco.json ...")
        data      = load_coco(split)
        class_map = build_coco_class_map(data)
        pool      = convert_split(split, data, class_map)

        if split == "train":
            train_pool = pool
        elif split == "valid":
            valid_pool = pool

    # Rééquilibrer le valid set
    rebalance_valid(train_pool, valid_pool)

    # Générer data.yaml
    generate_data_yaml()

    # Vérification
    verify_output()

    print("\n" + "=" * 57)
    print("  Conversion terminée avec succès")
    print("=" * 57 + "\n")


if __name__ == "__main__":
    main()
