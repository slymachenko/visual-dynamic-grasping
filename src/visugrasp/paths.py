import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

# Data
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data")).resolve()
DATA_IMAGES_DIR = DATA_DIR / "images"  # <object>/*.bmp; bg.bmp
DATA_CALIBRATION_DIR = DATA_DIR / "calibration"
DATA_TEMPLATES_DIR = DATA_DIR / "templates"

# Calibration
INTRINSICS_PATH = DATA_CALIBRATION_DIR / "intrinsics.npz"
EXTRINSICS_PATH = DATA_CALIBRATION_DIR / "extrinsics.npz"
# chessboard views
INTRINSICS_IMAGES_DIR = DATA_CALIBRATION_DIR / "intrinsics_images"
# board lying on the table
EXTRINSICS_IMAGE_PATH = DATA_CALIBRATION_DIR / "extrinsics_board.png"
# x,y,z [mm] per touched corner
TOUCH_POINTS_PATH = DATA_CALIBRATION_DIR / "touch_points.csv"
