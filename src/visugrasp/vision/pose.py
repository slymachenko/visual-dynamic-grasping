"""2D pose of a blob in the image: PCA for a first guess, ICP against the template to refine."""

from dataclasses import dataclass

import numpy as np

from visugrasp.config import IcpConfig
from visugrasp.vision.templates import Template


@dataclass
class Pose2D:
    x: float  # pixel
    y: float  # pixel
    theta: float  # [rad] orientation of the template in the image


def find_blobs(mask: np.ndarray, min_area: int):
    """measure.label + regionprops. Returns regionprops list."""
    raise NotImplementedError


def pca_pose(region_mask: np.ndarray) -> Pose2D:
    """Barycenter + first principal direction of the foreground pixels."""
    raise NotImplementedError


class PoseEstimator:
    def __init__(self, cfg: IcpConfig = IcpConfig()):
        self.cfg = cfg

    def estimate(self, template: Template, blob_mask: np.ndarray) -> Pose2D:
        """PCA initial guess -> move template contour there -> icp() -> compose the transformations."""
        raise NotImplementedError
