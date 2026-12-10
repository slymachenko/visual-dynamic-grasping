"""All tunable parameters in one place. Plain frozen dataclasses, no framework.
Secrets and machine-specific values (FANUC_IP) come from the environment / .env (see paths.py).
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class ChessboardConfig:
    columns: int = 9  # internal corners, long side
    rows: int = 7  # internal corners, short side
    square_size: float = 30.0  # [mm]


@dataclass(frozen=True)
class CameraConfig:
    exposure_us: float = 13000.0
    width: int = 3088
    height: int = 2064
    timeout_ms: int = 5000


@dataclass(frozen=True)
class SegmentationConfig:
    blur_sigma: float = 3.0
    min_area: int = 1000  # [px]
    closing_radius: int = 3  # [px]
    max_hole_area: int = 2000  # [px]


@dataclass(frozen=True)
class IcpConfig:
    max_iterations: int = 300
    distance_threshold: float = 50.0
    point_pairs_threshold: int = 10


@dataclass(frozen=True)
class RobotConfig:
    ip: str | None = field(default_factory=lambda: os.getenv("FANUC_IP"))
    fast_speed: int = 250  # [mm/s]
    slow_speed: int = 50  # [mm/s]
    pose_base: tuple = (167, 0, 50, -180, 0, 0)  # [x, y, z mm, rx, ry, rz deg]
    approach_height: float = 50.0  # [mm] above grasp/place pose
    place_clearance: float = (
        5.0  # [mm] objects are released this far above the slot surface
    )
    gripper_wait_s: float = (
        0.5  # [s] pause after open/close so the gripper finishes moving
    )


@dataclass(frozen=True)
class Config:
    chessboard: ChessboardConfig = field(default_factory=ChessboardConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    icp: IcpConfig = field(default_factory=IcpConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
