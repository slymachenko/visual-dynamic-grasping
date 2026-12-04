"""Runtime use of both calibrations: undistortion and pixel -> robot mapping."""

import numpy as np
import cv2

from visugrasp.calibration.extrinsics import Extrinsics
from visugrasp.calibration.intrinsics import Intrinsics
from visugrasp.calibration.transforms import transform_points


class CameraModel:
    def __init__(self, intrinsics: Intrinsics, extrinsics: Extrinsics):
        self.intr = intrinsics
        self.extr = extrinsics
        # Undistortion maps (computed once)
        w, h = intrinsics.image_size
        self._map1, self._map2 = cv2.initUndistortRectifyMap(
            intrinsics.mtx, intrinsics.dist, None, extrinsics.newK, (w, h), cv2.CV_16SC2
        )

    @classmethod
    def from_files(cls) -> "CameraModel":
        return cls(Intrinsics.load(), Extrinsics.load())

    def undistort(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.remap(bgr, self._map1, self._map2, cv2.INTER_LINEAR)

    def pixel_to_robot(self, u: float, v: float, height: float = 0.0) -> np.ndarray:
        """Robot coordinates of pixel (u, v) of the UNDISTORTED image, `height` mm above the table.
        Assumes the table is perpendicular to the optical axis (see Z_table)."""
        K = self.extr.newK
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        Z = self.extr.Z_table - height
        p_c = np.array([(u - cx) / fx * Z, (v - cy) / fy * Z, Z])
        return transform_points(self.extr.T_rc, p_c[None, :])[0]
