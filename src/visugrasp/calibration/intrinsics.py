"""Intrinsic calibration"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.paths import INTRINSICS_PATH


@dataclass
class Intrinsics:
    mtx: np.ndarray  # 3x3 camera matrix
    dist: np.ndarray  # distortion coefficients
    image_size: tuple  # (w, h)
    rms: float = 0.0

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
        self.objpoints, self.imgpoints = [], []

    def add_image(self, bgr: np.ndarray) -> bool:
        """Detect corners; keep them if found. Returns whether the board was found."""
        raise NotImplementedError

    def calibrate(self) -> Intrinsics:
        """cv2.calibrateCamera on the collected views."""
        raise NotImplementedError
