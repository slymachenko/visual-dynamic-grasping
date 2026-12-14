import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

LOGS_DIR = ROOT_DIR / "logs"

# Data
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data")).resolve()
DATA_IMAGES_DIR = DATA_DIR / "images"  # <object>/*.bmp; bg.bmp
DATA_CALIBRATION_DIR = DATA_DIR / "calibration"
DATA_TEMPLATES_DIR = DATA_DIR / "templates"

# Calibration
INTRINSICS_PATH = DATA_CALIBRATION_DIR / "intrinsics.npz"
EXTRINSICS_PATH = DATA_CALIBRATION_DIR / "extrinsics.npz"
INTRINSICS_IMAGES_DIR = DATA_CALIBRATION_DIR / "intrinsics_images"  # chessboard views
EXTRINSICS_IMAGE_PATH = (
    DATA_CALIBRATION_DIR / "extrinsics_board.png"
)  # board lying on the table
TOUCH_POINTS_PATH = (
    DATA_CALIBRATION_DIR / "touch_points.csv"
)  # x,y,z [mm] per touched corner

# Templates
BACKGROUND_PATH = DATA_IMAGES_DIR / "bg.bmp"

# Offline
SCENES_DIR = DATA_IMAGES_DIR / "scenes"  # saved table images
