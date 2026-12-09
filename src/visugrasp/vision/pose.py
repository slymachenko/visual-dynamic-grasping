"""2D pose of a blob in the image: PCA for a first guess, ICP against the template to refine"""

import math
from dataclasses import dataclass

import numpy as np
from skimage import measure
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from visugrasp.config import IcpConfig
from visugrasp.vision.icp import external_contour_points, icp
from visugrasp.vision.templates import Template


@dataclass
class Pose2D:
    x: float  # [px] position of the template barycenter in the image
    y: float  # [px]
    theta: float  # [rad] rotation that maps the template onto the blob
    residual: float = 0.0  # [px] mean contour distance after ICP (quality indicator)


def find_blobs(mask: np.ndarray, min_area: int) -> list:
    """Connected components larger than min_area. Returns regionprops entries."""
    labels = measure.label(mask, connectivity=2)
    return [r for r in measure.regionprops(labels) if r.area > min_area]


def pca_pose(mask: np.ndarray, offset=(0, 0)) -> Pose2D:
    """Barycenter and direction of the first principal axis of the foreground pixels.
    `offset` = (x, y) of the mask's corner in the full image."""
    y_coords, x_coords = np.nonzero(mask)
    pixels = np.column_stack((x_coords, y_coords)) + np.asarray(offset)
    pca = PCA(n_components=2).fit(pixels)
    vx, vy = pca.components_[0]
    return Pose2D(pca.mean_[0], pca.mean_[1], math.atan2(vy, vx))


def _rotation(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


class PoseEstimator:
    def __init__(self, cfg: IcpConfig = IcpConfig()):
        self.cfg = cfg

    def estimate(self, template: Template, region) -> Pose2D:
        """region: regionprops entry of the blob.

        PCA gives position and axis, but the axis has a 180 degree ambiguity, so ICP is run from both
        orientations and the one with the smaller contour residual wins."""
        offset = (region.bbox[1], region.bbox[0])  # (x, y) of the bbox corner
        blob = pca_pose(region.image, offset)
        ref = pca_pose(template.mask)
        blob_contour = external_contour_points(region.image) + np.asarray(
            offset, dtype=np.float32
        )
        template_contour = external_contour_points(template.mask)
        nbrs = NearestNeighbors(n_neighbors=1).fit(blob_contour)

        best = None
        for flip in (0.0, math.pi):
            theta = blob.theta - ref.theta + flip
            start = (template_contour - [ref.x, ref.y]) @ _rotation(theta).T + [
                blob.x,
                blob.y,
            ]
            history, aligned = icp(
                blob_contour,
                start,
                max_iterations=self.cfg.max_iterations,
                distance_threshold=self.cfg.distance_threshold,
                point_pairs_threshold=self.cfg.point_pairs_threshold,
            )
            residual = float(nbrs.kneighbors(aligned)[0].mean())
            if best is None or residual < best.residual:
                center = np.array([blob.x, blob.y])
                for T in history:  # compose the ICP corrections
                    center = T[:, :2] @ center + T[:, 2]
                    theta += math.atan2(T[1, 0], T[0, 0])
                best = Pose2D(
                    center[0],
                    center[1],
                    math.atan2(math.sin(theta), math.cos(theta)),
                    residual,
                )
        return best
