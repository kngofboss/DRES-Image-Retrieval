
from pathlib import Path

from core.config import DATA_DIR


def resolve_image(image_path):

    path = (
        DATA_DIR / image_path
    ).resolve()

    root = DATA_DIR.resolve()

    if root not in path.parents:
        raise ValueError("Invalid image path")

    if not path.exists():
        raise FileNotFoundError(str(path))

    return path

