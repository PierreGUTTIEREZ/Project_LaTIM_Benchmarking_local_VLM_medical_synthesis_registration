"""Rendu d'une coupe de CT (en HU) en image PNG pour les VLM.

L'image ne contient que la coupe : aucun texte, aucune légende, aucune information sur le
modèle qui l'a produite ni sur sa qualité.
"""

import numpy as np
from PIL import Image


def window(slice_hu, hu_min, hu_max):
    """HU -> niveaux de gris 0-255 : sous hu_min c'est noir, au-dessus de hu_max c'est blanc."""
    scaled = (np.clip(slice_hu, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
    return np.round(scaled * 255).astype(np.uint8)


def body_box(mask_slice, margin):
    """Boîte carrée (haut, bas, gauche, droite) qui contient le corps, avec une marge en pixels.

    La boîte peut déborder de l'image : crop() complète alors avec de l'air.
    """
    height, width = mask_slice.shape
    rows = np.flatnonzero(mask_slice.any(axis=1))
    cols = np.flatnonzero(mask_slice.any(axis=0))
    if rows.size == 0:
        # Pas de corps sur cette coupe : on garde l'image entière, rendue carrée.
        rows, cols = np.array([0, height - 1]), np.array([0, width - 1])

    size = max(rows[-1] - rows[0], cols[-1] - cols[0]) + 1 + 2 * margin
    top = (rows[0] + rows[-1] + 1) // 2 - size // 2
    left = (cols[0] + cols[-1] + 1) // 2 - size // 2
    return top, top + size, left, left + size


def crop(slice_hu, box, fill):
    """Découpe la boîte dans la coupe, en complétant avec `fill` si elle déborde."""
    top, bottom, left, right = box
    height, width = slice_hu.shape
    pad = max(0, -top, -left, bottom - height, right - width)
    padded = np.pad(slice_hu, pad, constant_values=fill)
    return padded[top + pad:bottom + pad, left + pad:right + pad]


def render_slice(slice_hu, style):
    """Coupe en HU (déjà recadrée, carrée) -> image PIL de style['size'] × style['size'] pixels."""
    windows = style["windows"]
    if len(windows) not in (1, 3):
        raise ValueError(f"Un style de rendu doit avoir 1 ou 3 fenêtres, pas {len(windows)}.")

    channels = [window(slice_hu, hu_min, hu_max) for hu_min, hu_max in windows]
    array = channels[0] if len(channels) == 1 else np.stack(channels, axis=-1)
    image = Image.fromarray(array)
    return image.resize((style["size"], style["size"]), Image.Resampling.LANCZOS)


def render_source(slice_source, scale, size):
    """Coupe d'IRM (déjà recadrée, carrée) -> image PIL en niveaux de gris de size × size pixels.

    L'IRM n'a pas d'unité absolue : on la divise par `scale` (le 99,5e percentile du volume dans
    le corps, comme pour l'entraînement du U-Net).
    """
    scaled = np.clip(slice_source / scale, 0, 1)
    image = Image.fromarray(np.round(scaled * 255).astype(np.uint8))
    return image.resize((size, size), Image.Resampling.LANCZOS)


def side_by_side(*images):
    """Plusieurs images PIL -> une seule image, côte à côte de gauche à droite."""
    if len({image.mode for image in images}) > 1:
        images = [image.convert("RGB") for image in images]
    row = Image.new(images[0].mode, (sum(image.width for image in images), max(image.height for image in images)))
    x = 0
    for image in images:
        row.paste(image, (x, 0))
        x += image.width
    return row


def grid(rows):
    """Lignes d'images PIL -> une seule image : chaque ligne côte à côte, les lignes l'une sous l'autre."""
    lines = [side_by_side(*row) for row in rows]
    if len({line.mode for line in lines}) > 1:
        lines = [line.convert("RGB") for line in lines]
    image = Image.new(lines[0].mode, (max(line.width for line in lines), sum(line.height for line in lines)))
    y = 0
    for line in lines:
        image.paste(line, (0, y))
        y += line.height
    return image
