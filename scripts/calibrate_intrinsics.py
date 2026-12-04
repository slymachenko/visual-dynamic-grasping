"""Intrinsic calibration.

# grab chessboard views with the Basler (Enter = save, q = stop)
python scripts/calibrate_intrinsics.py --acquire

# calibrate from the saved views
python scripts/calibrate_intrinsics.py
"""

import argparse

import cv2

from visugrasp.calibration.chessboard import Chessboard
from visugrasp.calibration.intrinsics import IntrinsicsCalibrator
from visugrasp.config import Config
from visugrasp.hardware.camera import BaslerCamera
from visugrasp.paths import INTRINSICS_IMAGES_DIR, INTRINSICS_PATH

cfg = Config()


def acquire() -> None:
    INTRINSICS_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    board, camera = Chessboard(cfg.chessboard), BaslerCamera(cfg.camera)
    n = len(list(INTRINSICS_IMAGES_DIR.glob("*.png")))

    while input("Move the board, Enter to grab (q to stop): ").strip().lower() != "q":
        frame = camera.grab()
        found = board.find_corners(frame) is not None
        print("board found" if found else "board NOT found, not saved")
        if found:
            cv2.imwrite(str(INTRINSICS_IMAGES_DIR / f"view_{n:03d}.png"), frame)
            n += 1

    camera.close()


def calibrate() -> None:
    calibrator = IntrinsicsCalibrator(Chessboard(cfg.chessboard))

    files = sorted(INTRINSICS_IMAGES_DIR.glob("*.png"))
    for f in files:
        ok = calibrator.add_image(cv2.imread(str(f)))
        print(f"{f.name:30s} {'OK' if ok else 'board NOT found'}")

    result = calibrator.calibrate()
    result.save()

    print(
        f"{len(calibrator.imgpoints)}/{len(files)} views used, RMS = {result.rms:.3f} px -> {INTRINSICS_PATH}"
    )


def main():
    parser = argparse.ArgumentParser(description="Intrinsic Calibration CLI")
    parser.add_argument(
        "--acquire",
        action="store_true",
        help="acquire chessboard views with the Basler camera (Enter = save, q = stop)",
    )

    if parser.parse_args().acquire:
        acquire()
    else:
        calibrate()


if __name__ == "__main__":
    main()
