"""Chessboard definition shared by intrinsic and extrinsic calibration."""

import cv2
import numpy as np

from visugrasp.config import ChessboardConfig

# Termination criteria for sub-pixel refinement: stop after 30 iterations or when the corner moves < 0.001 px
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


class Chessboard:
    def __init__(self, cfg: ChessboardConfig = ChessboardConfig()):
        self.columns, self.rows = cfg.columns, cfg.rows
        self.pattern_size = (cfg.columns, cfg.rows)
        # corner coordinates in the board frame (Z = 0)
        pts = np.zeros((cfg.columns * cfg.rows, 3), np.float32)
        pts[:, :2] = np.mgrid[0 : cfg.columns, 0 : cfg.rows].T.reshape(-1, 2)
        self.points = pts * cfg.square_size

    @property
    def touch_corner_ids(self) -> list[int]:
        """Default corners to touch with the robot"""
        c, r = self.columns, self.rows
        return [0, c - 1, (r - 2) * c, (r - 1) * c - 1]

    def find_corners(self, bgr: np.ndarray):
        """Sub-pixel corners of shape (N, 1, 2), or None if the board is not found."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
        if not found:
            return None
        return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
