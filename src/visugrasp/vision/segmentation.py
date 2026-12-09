"""Binary masks by background subtraction"""

import numpy as np
from scipy import ndimage as ndi
from skimage import color, filters, measure, morphology

from visugrasp.config import SegmentationConfig


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return color.rgb2gray(bgr[..., ::-1])


class BackgroundSegmenter:
    """blur -> |image - background| -> Otsu -> fill holes.
    Small noise blobs are not removed here: find_blobs() filters by area."""

    def __init__(
        self, background_bgr: np.ndarray, cfg: SegmentationConfig = SegmentationConfig()
    ):
        self.cfg = cfg
        self.bg = filters.gaussian(to_gray(background_bgr), sigma=cfg.blur_sigma)

    def segment(self, bgr: np.ndarray) -> np.ndarray:
        """Full-size boolean mask of everything that differs from the background."""
        blurred = filters.gaussian(to_gray(bgr), sigma=self.cfg.blur_sigma)
        diff = np.abs(
            blurred - self.bg
        )  # abs: objecbgrts may be lighter or darker than the table
        mask = diff > filters.threshold_otsu(diff)

        if self.cfg.closing_radius > 0:
            mask = morphology.closing(mask, morphology.disk(self.cfg.closing_radius))

        return morphology.remove_small_holes(mask, max_size=self.cfg.max_hole_area)


def crop_to_object(mask: np.ndarray) -> np.ndarray:
    """Largest connected component of `mask`, cropped to its bounding box."""
    regions = measure.regionprops(measure.label(mask, connectivity=2))
    if not regions:
        raise ValueError("Empty mask: no object found")
    return max(regions, key=lambda r: r.area).image
