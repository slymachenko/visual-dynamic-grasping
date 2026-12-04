"""homogeneous-transform helpers. Units: mm"""

import cv2
import numpy as np


def build_transform_matrix(R, t) -> np.ndarray:
    """4x4 transform from a rotation matrix (or Rodrigues vector) and a translation"""
    R = np.asarray(R, dtype=float)
    if R.size == 3:
        R, _ = cv2.Rodrigues(R)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (n, 3) array of points"""
    return (T[:3, :3] @ pts.T).T + T[:3, 3]
