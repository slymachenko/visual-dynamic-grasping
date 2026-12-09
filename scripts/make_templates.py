"""CLI: data/images/<object>/*.bmp + data/images/bg.bmp -> data/templates/<object>.npy
Images are undistorted first when the calibration files exist, so templates match runtime images.
"""

from visugrasp.calibration.camera_model import CameraModel
from visugrasp.config import Config
from visugrasp.objects import OBJECTS
from visugrasp.paths import EXTRINSICS_PATH, INTRINSICS_PATH
from visugrasp.vision.templates import build_all


def main():
    kwargs = {"cfg": Config().segmentation}
    if INTRINSICS_PATH.exists() and EXTRINSICS_PATH.exists():
        kwargs["preprocess"] = CameraModel.from_files().undistort
    else:
        print("Calibration files not found: images are NOT undistorted")

    build_all(list(OBJECTS), **kwargs)


if __name__ == "__main__":
    main()
