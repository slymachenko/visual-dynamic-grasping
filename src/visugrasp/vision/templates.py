"""Binary mask templates: generated once from images in data/images, loaded at runtime."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visugrasp.config import SegmentationConfig
from visugrasp.paths import BACKGROUND_PATH, DATA_IMAGES_DIR, DATA_TEMPLATES_DIR


@dataclass
class Template:
    name: str
    mask: np.ndarray  # cropped binary mask

    def save(self, folder: Path = DATA_TEMPLATES_DIR) -> None:
        np.save(folder / f"{self.name}.npy", self.mask)

    @classmethod
    def load(cls, name: str, folder: Path = DATA_TEMPLATES_DIR) -> "Template":
        return cls(name, np.load(folder / f"{name}.npy"))


def build_template(
    name: str,
    images_dir: Path = DATA_IMAGES_DIR,
    background_path: Path = BACKGROUND_PATH,
    cfg: SegmentationConfig = SegmentationConfig(),
) -> Template:
    """data/images/<name>/*.bmp + bg.bmp -> BackgroundSegmenter -> crop_to_object -> Template."""
    raise NotImplementedError


def build_all(object_names: list[str]) -> None:
    for name in object_names:
        build_template(name).save()
