"""Extrinsic calibration camera -> robot"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.calibration.intrinsics import Intrinsics
from visugrasp.paths import EXTRINSICS_PATH


def rigid_registration(x: np.ndarray, y: np.ndarray, estimate_scale: bool = False):
    """Umeyama: R, t, c such that y ~ c R x + t"""
    raise NotImplementedError


@dataclass
class Extrinsics:
    T_rc: np.ndarray  # 4x4 camera -> robot
    newK: np.ndarray  # camera matrix of the undistorted image
    Z_table: float  # table depth in camera frame [mm]

    def save(self, path: Path = EXTRINSICS_PATH) -> None:
        np.savez(path, T_rc=self.T_rc, newK=self.newK, Z_table=self.Z_table)

    @classmethod
    def load(cls, path: Path = EXTRINSICS_PATH) -> "Extrinsics":
        with np.load(path) as d:
            return cls(d["T_rc"], d["newK"], float(d["Z_table"]))


class ExtrinsicsCalibrator:
    def __init__(self, intrinsics: Intrinsics, chessboard: Chessboard):
        self.intrinsics = intrinsics
        self.chessboard = chessboard

    def estimate_board_pose(self, bgr: np.ndarray):
        """Undistort, find corners, solvePnP. Returns (T_cb, newK, undistorted image)."""
        raise NotImplementedError

    def calibrate(
        self,
        pnt_cam: np.ndarray,
        pnt_rob: np.ndarray,
        T_cb: np.ndarray,
        newK: np.ndarray,
    ) -> Extrinsics:
        """Register touched corners (camera vs robot coords), derive Z_table from the board pose."""
        raise NotImplementedError
