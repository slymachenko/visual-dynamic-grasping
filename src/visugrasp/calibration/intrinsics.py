"""Intrinsic calibration"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.paths import INTRINSICS_PATH


@dataclass
class Intrinsics:
    mtx: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # distortion coefficients
    image_size: tuple  # (w, h)
    rms: float = 0.0  # reprojection error [px]

    def save(self, path: Path = INTRINSICS_PATH) -> None:
        np.savez(
            path,
            mtx=self.mtx,
            dist=self.dist,
            image_size=np.array(self.image_size),
            rms=self.rms,
        )

    @classmethod
    def load(cls, path: Path = INTRINSICS_PATH) -> "Intrinsics":
        with np.load(path) as d:
            return cls(
                d["mtx"],
                d["dist"],
                tuple(int(v) for v in d["image_size"]),
                float(d["rms"]),
            )


class IntrinsicsCalibrator:
    def __init__(self, chessboard: Chessboard):
        self.chessboard = chessboard
        self.objpoints = []  # board corners, identical for every view
        self.imgpoints = []  # detected corners per view
        self.image_size = None

    def add_image(self, bgr: np.ndarray) -> bool:
        """Keep the view if the board is found. Returns whether it was found"""
        corners = self.chessboard.find_corners(bgr)
        if corners is None:
            return False
        self.objpoints.append(self.chessboard.points)
        self.imgpoints.append(corners)
        self.image_size = bgr.shape[1::-1]  # (width, height) for OpenCV
        return True

    def calibrate(self) -> Intrinsics:
        if len(self.imgpoints) < 10:
            raise RuntimeError(
                f"Only {len(self.imgpoints)} usable views, at least 10 should be provided"
            )
        rms, mtx, dist, _, _ = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, self.image_size, None, None
        )
        return Intrinsics(mtx, dist, tuple(self.image_size), float(rms))
