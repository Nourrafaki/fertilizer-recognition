"""
ÉTAPE 2 — Validation du dataset Fertilizer (format COCO)

Ce script vérifie :
  1. Présence des fichiers JSON et images
  2. Cohérence annotations ↔ images (tous les ids, fichiers)
  3. Validité des bounding boxes (coordonnées dans les limites)
  4. Intégrité des images (corruption détectée par PIL)
  5. Équilibre des classes par split

Sortie : rapport texte + code de retour (0 = OK, 1 = erreurs)
"""

import json
import os
import sys
from collections import defaultdict, Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Force UTF-8 output on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ─── Chemins ──────────────────────────────────────────────────────────────────
DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset" / "raw"
REPORT_PATH  = DATASET_PATH / "validation_report.txt"
SPLITS       = ["train", "valid", "test"]


# ─── Rapport ──────────────────────────────────────────────────────────────────
class Report:
    def __init__(self):
        self._lines = []
        self.n_errors   = 0
        self.n_warnings = 0
        self.n_ok       = 0

    def _log(self, tag, msg):
        line = f"  {tag} {msg}"
        self._lines.append(line)
        print(line)

    def ok(self, msg):
        self.n_ok += 1
        self._log("[OK]      ", msg)

    def warn(self, msg):
        self.n_warnings += 1
        self._log("[ATTENTION]", msg)

    def error(self, msg):
        self.n_errors += 1
        self._log("[ERREUR]  ", msg)

    def section(self, title):
        sep = "-" * 55
        header = f"\n{sep}\n  {title}\n{sep}"
        self._lines.append(header)
        print(header)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self._lines))
            f.write(f"\n\nRésultat final : {self.n_errors} erreur(s), "
                    f"{self.n_warnings} avertissement(s), {self.n_ok} vérification(s) OK\n")


# ─── Validation bbox COCO ─────────────────────────────────────────────────────
def check_bbox(bbox, img_w, img_h):
    """
    Retourne une liste de problèmes pour une bbox COCO [x, y, w, h].
    Une bbox valide : x>=0, y>=0, w>0, h>0, x+w<=img_w, y+h<=img_h
    """
    x, y, w, h = bbox
    issues = []
    if x < 0:
        issues.append(f"x_min négatif ({x:.1f})")
    if y < 0:
        issues.append(f"y_min négatif ({y:.1f})")
    if w <= 0:
        issues.append(f"largeur invalide ({w:.1f})")
    if h <= 0:
        issues.append(f"hauteur invalide ({h:.1f})")
    if x + w > img_w:
        issues.append(f"bbox déborde en X ({x+w:.1f} > {img_w})")
    if y + h > img_h:
        issues.append(f"bbox déborde en Y ({y+h:.1f} > {img_h})")
    return issues


# ─── Validation d'un split ────────────────────────────────────────────────────
def validate_split(split, report):
    report.section(f"SPLIT : {split.upper()}")

    split_dir  = DATASET_PATH / split
    json_path  = split_dir / "_annotations.coco.json"

    # ── 1. Présence du dossier et du JSON ──────────────────────────────────
    if not split_dir.exists():
        report.error(f"Dossier manquant : {split_dir}")
        return {}

    if not json_path.exists():
        report.error(f"Fichier JSON manquant : {json_path}")
        return {}

    report.ok(f"Dossier '{split}/' trouvé")
    report.ok(f"_annotations.coco.json trouvé")

    # ── 2. Chargement du JSON ──────────────────────────────────────────────
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    images      = {img["id"]: img for img in data.get("images", [])}
    annotations = data.get("annotations", [])
    categories  = {cat["id"]: cat["name"] for cat in data.get("categories", [])}
    valid_cat_ids = set(categories.keys())

    report.ok(f"{len(images)} image(s) dans le JSON")
    report.ok(f"{len(annotations)} annotation(s) dans le JSON")
    report.ok(f"{len(categories)} catégorie(s) : {list(categories.values())}")

    # ── 3. Vérification présence des fichiers images ───────────────────────
    missing_files  = []
    existing_files = []

    for img_id, img_info in images.items():
        img_path = split_dir / img_info["file_name"]
        if not img_path.exists():
            missing_files.append(img_info["file_name"])
        else:
            existing_files.append(img_path)

    if missing_files:
        for f in missing_files:
            report.error(f"Image manquante sur disque : {f}")
    else:
        report.ok(f"Toutes les images référencées sont présentes sur disque")

    # Images sur disque sans entrée JSON
    disk_files = {p.name for p in split_dir.glob("*.jpg")}
    json_files = {img["file_name"] for img in images.values()}
    orphans    = disk_files - json_files - {"_annotations.coco.json"}
    if orphans:
        for f in orphans:
            report.warn(f"Image sans annotation JSON : {f}")
    else:
        report.ok("Pas d'images orphelines (toutes ont une entrée JSON)")

    # ── 4. Images sans annotation ──────────────────────────────────────────
    annotated_ids = {ann["image_id"] for ann in annotations}
    unannotated   = [img["file_name"] for img_id, img in images.items()
                     if img_id not in annotated_ids]

    if unannotated:
        for f in unannotated:
            report.warn(f"Image sans annotation : {f}")
    else:
        report.ok("Chaque image possède au moins une annotation")

    # ── 5. Validation des bounding boxes ──────────────────────────────────
    bbox_errors = 0
    for ann in annotations:
        img_info = images.get(ann["image_id"])
        if img_info is None:
            report.error(f"Annotation {ann['id']} pointe vers image_id "
                         f"{ann['image_id']} introuvable dans le JSON")
            continue

        issues = check_bbox(
            ann["bbox"],
            img_info["width"],
            img_info["height"]
        )
        for issue in issues:
            report.error(f"Bbox invalide [ann id={ann['id']}, "
                         f"img={img_info['file_name']}] : {issue}")
            bbox_errors += 1

        if ann["category_id"] not in valid_cat_ids:
            report.error(f"Catégorie inconnue {ann['category_id']} "
                         f"[ann id={ann['id']}]")

    if bbox_errors == 0:
        report.ok("Toutes les bounding boxes sont valides")

    # ── 6. Détection d'images corrompues ──────────────────────────────────
    corrupted = []
    size_mismatches = []

    for img_path in existing_files:
        img_id   = next(i for i, v in images.items()
                        if v["file_name"] == img_path.name)
        img_info = images[img_id]

        try:
            with Image.open(img_path) as pil_img:
                pil_img.verify()          # détecte corruption bas niveau

            # Ouvrir à nouveau pour lire les dimensions (verify() ferme le handle)
            with Image.open(img_path) as pil_img:
                real_w, real_h = pil_img.size

            if real_w != img_info["width"] or real_h != img_info["height"]:
                size_mismatches.append(
                    f"{img_path.name} : JSON={img_info['width']}x{img_info['height']}, "
                    f"réel={real_w}x{real_h}"
                )
        except (UnidentifiedImageError, Exception) as e:
            corrupted.append(f"{img_path.name} : {e}")

    if corrupted:
        for msg in corrupted:
            report.error(f"Image corrompue : {msg}")
    else:
        report.ok(f"Aucune image corrompue ({len(existing_files)} vérifiées)")

    if size_mismatches:
        for msg in size_mismatches:
            report.warn(f"Dimensions incohérentes : {msg}")
    else:
        report.ok("Dimensions JSON cohérentes avec les fichiers réels")

    # ── 7. Distribution des classes ────────────────────────────────────────
    cat_counts = Counter()
    for ann in annotations:
        name = categories.get(ann["category_id"], f"id={ann['category_id']}")
        if ann["category_id"] != 0:   # exclure la superclasse
            cat_counts[name] += 1

    report.ok(f"Distribution des classes dans '{split}' :")
    for cat_name in sorted(cat_counts):
        bar   = "#" * cat_counts[cat_name]
        print(f"       {cat_name:<12} : {cat_counts[cat_name]:>2}  {bar}")

    # Alerte classes absentes
    all_classes = {v for k, v in categories.items() if k != 0}
    missing_cls = all_classes - set(cat_counts.keys())
    for cls in sorted(missing_cls):
        report.warn(f"Classe '{cls}' absente de ce split")

    return cat_counts


# ─── Point d'entrée ───────────────────────────────────────────────────────────
def main():
    report = Report()
    print("\n" + "=" * 57)
    print("  VALIDATION DATASET FERTILIZER (COCO)")
    print("=" * 57)
    print(f"  Dataset : {DATASET_PATH}")

    global_counts = Counter()

    for split in SPLITS:
        counts = validate_split(split, report)
        global_counts += counts

    # ── Résumé global ─────────────────────────────────────────────────────
    report.section("RÉSUMÉ GLOBAL")

    report.ok(f"Total classes détectées : {sum(global_counts.values())} annotations")
    print()
    print("  Distribution globale :")
    for cat_name in sorted(global_counts):
        count = global_counts[cat_name]
        pct   = count / sum(global_counts.values()) * 100
        bar   = "#" * count
        print(f"    {cat_name:<12} : {count:>2} ({pct:.1f}%)  {bar}")

    # ── Résultat final ────────────────────────────────────────────────────
    print("\n" + "=" * 57)
    status = "SUCCÈS" if report.n_errors == 0 else "ÉCHEC"
    print(f"  Résultat : {status}")
    print(f"  {report.n_ok} vérification(s) OK")
    print(f"  {report.n_warnings} avertissement(s)")
    print(f"  {report.n_errors} erreur(s)")
    print("=" * 57 + "\n")

    report.save(REPORT_PATH)
    print(f"  Rapport sauvegardé : {REPORT_PATH}\n")

    return 0 if report.n_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
