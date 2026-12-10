"""Conversion between the FANUC pose format and SE3.

FANUC: [x, y, z, W, P, R] in mm and degrees, with R_matrix = Rz(R) @ Ry(P) @ Rx(W) (fixed axes).
SE3: metres, 4x4 matrix. Plain numpy, so it does not depend on the spatialmath Euler conventions.
"""

import math

import numpy as np
from spatialmath import SE3


def pose6_to_se3(pose6) -> SE3:
    x, y, z, w, p, r = pose6
    w, p, r = math.radians(w), math.radians(p), math.radians(r)
    Rx = np.array(
        [[1, 0, 0], [0, math.cos(w), -math.sin(w)], [0, math.sin(w), math.cos(w)]]
    )
    Ry = np.array(
        [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
    )
    Rz = np.array(
        [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]]
    )
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.array([x, y, z]) / 1000.0
    return SE3(T)


def se3_to_pose6(T: SE3) -> list[float]:
    R = T.A[:3, :3]
    p = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(R[2, 0]) < 1 - 1e-9:
        w = math.atan2(R[2, 1], R[2, 2])
        r = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock (P = +-90 deg): put everything in W, R = 0
        r = 0.0
        w = (
            math.atan2(R[0, 1], R[0, 2])
            if R[2, 0] < 0
            else math.atan2(-R[0, 1], -R[0, 2])
        )
    x, y, z = T.A[:3, 3] * 1000.0
    return [
        float(x),
        float(y),
        float(z),
        math.degrees(w),
        math.degrees(p),
        math.degrees(r),
    ]
