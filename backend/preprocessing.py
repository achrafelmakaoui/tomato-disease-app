"""Prétraitement partagé : le notebook d'entraînement doit utiliser ces mêmes fonctions."""
import io

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Retourne un tableau (224, 224, 3) float32 normalisé dans [-1, 1] (MobileNetV2)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 127.5 - 1.0


def prepare_bytes(data: bytes) -> np.ndarray:
    """Décode un fichier image puis applique le prétraitement."""
    with Image.open(io.BytesIO(data)) as image:
        return prepare_image(image)
