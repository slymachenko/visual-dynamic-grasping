"""Binary masks by background subtraction"""

import numpy as np
from scipy import ndimage as ndi
from skimage import color, filters, measure, morphology

from visugrasp.config import SegmentationConfig


def to_uint8_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure image is uint8 in [0, 255] regardless of whether input is float [0, 1] or uint8."""
    if np.issubdtype(img.dtype, np.floating):
        if img.max() <= 1.0:
            img = img * 255.0
        return np.clip(img, 0, 255).astype(np.uint8)
    return img.astype(np.uint8)


def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image (any numeric dtype) to float LAB image."""
    rgb = to_uint8_bgr(bgr)[..., ::-1]
    return color.rgb2lab(rgb)


class BackgroundSegmenter:
    """blur -> |image - background| -> Otsu -> fill holes.
    Small noise blobs are not removed here: find_blobs() filters by area."""

    def __init__(
        self, background_bgr: np.ndarray, cfg: SegmentationConfig = SegmentationConfig()
    ):
        self.cfg = cfg
        self.bg = filters.gaussian(
            bgr_to_lab(background_bgr), sigma=cfg.blur_sigma, channel_axis=-1
        )
        # ignore the black fisheye borders if they jitter slightly
        self.valid_mask = np.any(to_uint8_bgr(background_bgr) > 5, axis=-1)

    def segment(self, bgr: np.ndarray) -> np.ndarray:
        """Full-size boolean mask of everything that differs from the background."""
        curr_lab = bgr_to_lab(bgr)
        blurred = filters.gaussian(curr_lab, sigma=self.cfg.blur_sigma, channel_axis=-1)

        # Perceptual color difference (Delta E) -> 2D array (H, W)
        # Weighting L by 0.5 reduces false positives from soft object shadows
        delta = blurred - self.bg
        delta[..., 0] *= 0.5
        diff = np.linalg.norm(delta, axis=-1)
        diff[~self.valid_mask] = 0.0

        # Robust threshold for sparse foregrounds:
        # Estimates background noise via Median Absolute Deviation (MAD)
        med = np.median(diff[self.valid_mask])
        mad = np.median(np.abs(diff[self.valid_mask] - med))
        robust_std = 1.4826 * mad

        # Threshold is max of noise floor (e.g. 6 sigma) and a minimum perceptual diff (e.g. 8.0 in LAB)
        thresh = max(med + 6.0 * robust_std, 17.0)
        mask = diff > thresh

        if self.cfg.closing_radius > 0:
            mask = morphology.closing(mask, morphology.disk(self.cfg.closing_radius))

        return morphology.remove_small_holes(mask, max_size=self.cfg.max_hole_area)


def crop_to_object(mask: np.ndarray) -> np.ndarray:
    """Largest connected component of `mask`, cropped to its bounding box."""
    regions = measure.regionprops(measure.label(mask, connectivity=2))
    if not regions:
        raise ValueError("Empty mask: no object found")
    return max(regions, key=lambda r: r.area).image
