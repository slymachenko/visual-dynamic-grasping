"""Extrinsic calibration (camera -> robot).
1. Acquire a board view, shows the corners to touch
python scripts/calibrate_extrinsics.py --acquire

2. Touch the corners with the robot TCP, write x,y,z [mm] (robot base frame) into <DATA_DIR>/calibration/touch_points.csv

3. Compute and save extrinsics.npz
python scripts/calibrate_extrinsics.py
"""

import argparse

import cv2
import numpy as np

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.calibration.extrinsics import ExtrinsicsCalibrator
from visugrasp.calibration.intrinsics import Intrinsics
from visugrasp.config import Config
from visugrasp.hardware.camera import BaslerCamera
from visugrasp.paths import EXTRINSICS_IMAGE_PATH, EXTRINSICS_PATH, TOUCH_POINTS_PATH

cfg = Config()
board = Chessboard(cfg.chessboard)
calibrator = ExtrinsicsCalibrator(Intrinsics.load(), board)


def acquire() -> None:
    camera = BaslerCamera(cfg.camera)
    frame = camera.grab()
    camera.close()
    cv2.imwrite(str(EXTRINSICS_IMAGE_PATH), frame)

    undistorted, newK = calibrator.undistort(frame)
    corners = board.find_corners(undistorted)
    vis = undistorted.copy()

    for k, j in enumerate(board.touch_corner_ids):
        u, v = corners[j].ravel().astype(int)
        cv2.circle(vis, (u, v), 30, (0, 0, 255), 8)
        cv2.putText(
            vis, f"P{k}", (u + 35, v - 35), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 8
        )
    cv2.imwrite(
        str(EXTRINSICS_IMAGE_PATH.with_name("extrinsics_touch_corners.png")), vis
    )
    print(
        "Saved the image and extrinsics_touch_corners.png: follow their numeration order"
    )


def calibrate() -> None:
    frame = cv2.imread(str(EXTRINSICS_IMAGE_PATH))
    pnt_rob = np.loadtxt(TOUCH_POINTS_PATH, delimiter=",", ndmin=2)
    result = calibrator.calibrate(frame, pnt_rob)
    result.save()
    print(
        f"T_rc =\n{result.T_rc}\nZ_table = {result.Z_table:.1f} mm, residual RMS = {result.rms:.2f} mm -> {EXTRINSICS_PATH}"
    )


def main():
    parser = argparse.ArgumentParser(description="Extrinsic Calibration CLI")
    parser.add_argument(
        "--acquire",
        action="store_true",
        help="acquire a board view, shows the corners to touch",
    )

    if parser.parse_args().acquire:
        acquire()
    else:
        calibrate()


if __name__ == "__main__":
    main()
