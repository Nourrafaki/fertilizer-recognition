"""
ImageService — validation et annotation des images.
"""

import shutil
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from app.core.config import settings

OUTPUT_DIR = Path(settings.OUTPUT_DIR)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    "0-0-7"   : (255, 100, 100),
    "13-3-13" : (100, 200, 100),
    "18-0-9"  : (100, 100, 255),
    "18-24-12": (255, 200, 50),
    "19-0-7"  : (200, 100, 255),
    "26-2-11" : (50, 220, 220),
}


def validate_image(file_bytes: bytes, filename: str) -> None:
    """
    Valide qu'un fichier est une image valide et dans la taille limite.
    Lève ValueError si invalide.
    """
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Extension '{ext}' non autorisee. "
            f"Formats acceptes : {settings.ALLOWED_EXTENSIONS}"
        )

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.MAX_IMAGE_SIZE_MB:
        raise ValueError(
            f"Image trop grande ({size_mb:.1f} MB). "
            f"Maximum : {settings.MAX_IMAGE_SIZE_MB} MB"
        )

    try:
        import io
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
    except (UnidentifiedImageError, Exception) as e:
        raise ValueError(f"Fichier image corrompu ou invalide : {e}")


def save_temp_image(file_bytes: bytes, filename: str) -> Path:
    """Sauvegarde l'image reçue dans OUTPUT_DIR avec un nom unique."""
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    dest = OUTPUT_DIR / unique_name
    dest.write_bytes(file_bytes)
    return dest


def annotate_image(image_path: Path, bbox, class_name: str, confidence: float) -> Path:
    """
    Dessine la bbox et le label sur l'image, sauvegarde le résultat.
    Retourne le chemin de l'image annotée.
    """
    img   = Image.open(image_path).convert("RGB")
    draw  = ImageDraw.Draw(img)
    color = CLASS_COLORS.get(class_name, (255, 255, 0))

    x1, y1, x2, y2 = [int(v) for v in bbox]
    for t in range(4):
        draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

    label = f"{class_name}  {confidence * 100:.1f}%"
    try:
        font = ImageFont.truetype("arial.ttf", 32)
    except Exception:
        font = ImageFont.load_default()

    text_bbox = draw.textbbox((x1, y1 - 40), label, font=font)
    draw.rectangle(text_bbox, fill=color)
    draw.text((x1, y1 - 40), label, fill="white", font=font)

    out_path = image_path.parent / (image_path.stem + "_annotated" + image_path.suffix)
    img.save(out_path)
    return out_path
