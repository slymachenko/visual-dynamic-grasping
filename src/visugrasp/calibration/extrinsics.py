"""Extrinsic calibration camera -> robot"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.calibration.intrinsics import Intrinsics
from visugrasp.calibration.transforms import build_transform_matrix, transform_points
from visugrasp.paths import EXTRINSICS_PATH


def rigid_registration(x: np.ndarray, y: np.ndarray, estimate_scale: bool = False):
    """Umeyama (1991): R, t, c minimising 1/n sum ||y_i - (c R x_i + t)||^2. x, y: (n, 3)."""
    n = x.shape[0]
    mu_x, mu_y = x.mean(axis=0), y.mean(axis=0)
    x_dev, y_dev = x - mu_x, y - mu_y

    Sigma_xy = y_dev.T @ x_dev / n  # cross-covariance matrix
    sigma2_x = np.sum(x_dev**2) / n  # total variance of x

    U, D, Vt = np.linalg.svd(Sigma_xy)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:  # U V^T would be a reflection
        S[2, 2] = -1

    R = U @ S @ Vt
    c = np.trace(np.diag(D) @ S) / sigma2_x if estimate_scale else 1.0
    t = mu_y - c * R @ mu_x
    return R, t, c


@dataclass
class Extrinsics:
    T_rc: np.ndarray  # 4x4 camera -> robot
    newK: np.ndarray  # camera matrix of the undistorted image
    Z_table: float  # table depth along the optical axis [mm]
    rms: float = 0.0  # registration residual [mm]

    def save(self, path: Path = EXTRINSICS_PATH) -> None:
        np.savez(
            path, T_rc=self.T_rc, newK=self.newK, Z_table=self.Z_table, rms=self.rms
        )

    @classmethod
    def load(cls, path: Path = EXTRINSICS_PATH) -> "Extrinsics":
        with np.load(path) as d:
            return cls(d["T_rc"], d["newK"], float(d["Z_table"]), float(d["rms"]))


class ExtrinsicsCalibrator:
    def __init__(self, intrinsics: Intrinsics, chessboard: Chessboard):
        self.intr = intrinsics
        self.chessboard = chessboard

    def undistort(self, bgr: np.ndarray):
        """Returns (undistorted image, newK). alpha=1 keeps all pixels, as in the notebook."""
        w, h = self.intr.image_size
        newK, _ = cv2.getOptimalNewCameraMatrix(
            self.intr.mtx, self.intr.dist, (w, h), 1, (w, h)
        )
        return cv2.undistort(bgr, self.intr.mtx, self.intr.dist, None, newK), newK

    def board_pose(self, undistorted: np.ndarray, newK: np.ndarray) -> np.ndarray:
        """T_cb: board frame -> camera frame, via solvePnP (the image is already undistorted)."""
        corners = self.chessboard.find_corners(undistorted)
        if corners is None:
            raise RuntimeError("Chessboard not found in the extrinsics image")
        ok, rvec, tvec = cv2.solvePnP(
            self.chessboard.points, corners, newK, np.zeros(5)
        )
        if not ok:
            raise RuntimeError("solvePnP failed")
        return build_transform_matrix(rvec, tvec)

    def calibrate(
        self, bgr: np.ndarray, pnt_rob: np.ndarray, corner_ids: list[int] | None = None
    ) -> Extrinsics:
        """pnt_rob: (n, 3) robot coordinates [mm] of the touched corners, in the order of `corner_ids`."""
        corner_ids = corner_ids or self.chessboard.touch_corner_ids
        if pnt_rob.shape != (len(corner_ids), 3):
            raise ValueError(
                f"Expected {len(corner_ids)} touch points of shape (n, 3), got {pnt_rob.shape}"
            )

        undistorted, newK = self.undistort(bgr)
        T_cb = self.board_pose(undistorted, newK)

        pnt_cam = transform_points(
            T_cb, self.chessboard.points[corner_ids].astype(float)
        )
        R_rc, t_rc, _ = rigid_registration(pnt_cam, pnt_rob, estimate_scale=False)
        T_rc = build_transform_matrix(R_rc, t_rc)

        residuals = np.linalg.norm(pnt_rob - transform_points(T_rc, pnt_cam), axis=1)
        corners_cam = transform_points(T_cb, self.chessboard.points.astype(float))
        return Extrinsics(
            T_rc,
            newK,
            float(corners_cam[:, 2].mean()),
            float(np.sqrt(np.mean(residuals**2))),
        )
