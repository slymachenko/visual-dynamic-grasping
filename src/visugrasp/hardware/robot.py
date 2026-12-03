"""Thin wrapper around the external FANUC driver (src/fanuc/robot_control.py).

Driver API (units: mm, degrees):
    r = robot(ip)
    r.get_current_cart_pos()            -> [x, y, z, rx, ry, rz]
    r.move_to_pose(pose6, speed_mm_s)
    r.gripper_open() / r.gripper_close()
The wrapper is the only place that converts between this API and the project's SE3 poses.
"""
from spatialmath import SE3

from visugrasp.config import RobotConfig


class Robot:
    def __init__(self, cfg: RobotConfig = RobotConfig()):
        """Lazy `from fanuc.robot_control import robot` here; fail clearly if cfg.ip is None."""
        raise NotImplementedError

    def get_pose(self) -> SE3:
        raise NotImplementedError

    def move_to(self, T_B_G: SE3, speed: float | None = None) -> None:
        raise NotImplementedError

    def open_gripper(self) -> None:
        raise NotImplementedError

    def close_gripper(self) -> None:
        raise NotImplementedError

    def go_home(self) -> None:
        raise NotImplementedError

    def pick(self, T_B_G: SE3) -> None:
        raise NotImplementedError

    def place(self, T_B_G: SE3) -> None:
        raise NotImplementedError
