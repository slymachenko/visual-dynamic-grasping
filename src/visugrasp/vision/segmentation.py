"""Binary masks by background subtraction:
blur image and background -> |difference| -> Otsu -> fill holes -> remove small blobs -> (crop for templates).
"""

import numpy as np

from visugrasp.config import SegmentationConfig


class BackgroundSegmenter:
    def __init__(
        self, background_bgr: np.ndarray, cfg: SegmentationConfig = SegmentationConfig()
    ):
        raise NotImplementedError

    def segment(self, bgr: np.ndarray) -> np.ndarray:
        """Full-size boolean mask."""
        raise NotImplementedError


def crop_to_object(mask: np.ndarray) -> np.ndarray:
    """Crop a mask containing one object to its bounding box."""
    raise NotImplementedError
