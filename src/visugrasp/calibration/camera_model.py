"""Runtime use of both calibrations: undistortion and pixel -> robot mapping."""

import numpy as np

from visugrasp.calibration.extrinsics import Extrinsics
from visugrasp.calibration.intrinsics import Intrinsics


class CameraModel:
    def __init__(self, intrinsics: Intrinsics, extrinsics: Extrinsics):
        self.intr = intrinsics
        self.extr = extrinsics

    @classmethod
    def from_files(cls) -> "CameraModel":
        return cls(Intrinsics.load(), Extrinsics.load())

    def undistort(self, bgr: np.ndarray) -> np.ndarray:
        """cv2.undistort with newK"""
        raise NotImplementedError

    def pixel_to_robot(self, u: float, v: float, height: float = 0.0) -> np.ndarray:
        """Robot coordinates [mm] of an undistorted-image pixel, `height` mm above the table"""
        raise NotImplementedError
