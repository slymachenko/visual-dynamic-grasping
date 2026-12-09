"""Binary mask templates: generated once from images in data/images, loaded at runtime."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable
from PIL import Image

import cv2
import numpy as np
from skimage import measure

from visugrasp.config import SegmentationConfig
from visugrasp.paths import BACKGROUND_PATH, DATA_IMAGES_DIR, DATA_TEMPLATES_DIR
from visugrasp.vision.segmentation import BackgroundSegmenter, crop_to_object

IMAGE_SUFFIXES = {".bmp", ".png", ".jpg"}


@dataclass
class Template:
    name: str
    mask: np.ndarray  # cropped binary mask, one object

    @cached_property
    def area(self) -> int:
        return int(self.mask.sum())

    @cached_property
    def hu(self) -> np.ndarray:
        return measure.regionprops(self.mask.astype(int))[0].moments_hu

    def save(self, dir: Path = DATA_TEMPLATES_DIR) -> None:
        dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.mask.astype(bool)).save(dir / f"{self.name}.bmp")

    @classmethod
    def load(cls, name: str, dir: Path = DATA_TEMPLATES_DIR) -> "Template":
        with Image.open(dir / f"{name}.bmp") as img:
            mask = np.asarray(img.convert("1"), dtype=bool)
        return cls(name, mask)


def load_templates(
    names: list[str], dir: Path = DATA_TEMPLATES_DIR
) -> dict[str, Template]:
    return {name: Template.load(name, dir) for name in names}


def build_template(
    name: str,
    images_dir: Path = DATA_IMAGES_DIR,
    background_path: Path = BACKGROUND_PATH,
    cfg: SegmentationConfig = SegmentationConfig(),
    preprocess: Callable[[np.ndarray], np.ndarray] = lambda img: img,
) -> Template:
    """data/images/<name>/*.bmp + background -> segment -> largest blob, cropped -> Template.

    Several images of the object may be given: the mask with the median area is kept (robust against one bad segmentation). `preprocess` is typically CameraModel.undistort, so templates live in the same (undistorted) pixel space as the runtime images.
    """
    segmenter = BackgroundSegmenter(preprocess(cv2.imread(str(background_path))), cfg)
    files = sorted(
        p for p in (images_dir / name).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise FileNotFoundError(f"No images in {images_dir / name}")
    crops = [
        crop_to_object(segmenter.segment(preprocess(cv2.imread(str(f))))) for f in files
    ]
    crops.sort(key=lambda m: m.sum())
    return Template(name, crops[len(crops) // 2])


def build_all(object_names: list[str], **kwargs) -> None:
    for name in object_names:
        template = build_template(name, **kwargs)
        template.save()
        print(
            f"{name}: template {template.mask.shape[1]}x{template.mask.shape[0]} px, area {template.area}"
        )
