"""Wrapper around the FANUC driver (src/fanuc/robot_control.py).

Driver API (units: mm, degrees):
    r = robot(ip)
    r.get_current_cart_pos() -> [x, y, z, W, P, R]
    r.move_to_pose(pose6, speed_mm_s)
    r.gripper_open() / r.gripper_close()
This wrapper is the only place that converts between that API and the project's SE3 poses (metres).
"""

import logging
from time import sleep
from spatialmath import SE3

from visugrasp.config import RobotConfig
from visugrasp.hardware.poses import pose6_to_se3, se3_to_pose6

log = logging.getLogger(__name__)


class SimulatedDriver:
    """Stand-in for the FANUC driver (offline runs, tests): same four methods, only records the commands."""

    def __init__(self, start_pose=(167, 0, 50, -180, 0, 0)):
        self.pose = list(start_pose)
        self.log: list[tuple] = []

    def get_current_cart_pos(self):
        return list(self.pose)

    def move_to_pose(self, pose6, speed):
        self.pose = list(pose6)
        self.log.append(("move", [round(v, 1) for v in pose6], speed))

    def gripper_open(self):
        self.log.append(("open",))

    def gripper_close(self):
        self.log.append(("close",))


class Robot:
    def __init__(self, cfg: RobotConfig = RobotConfig(), driver=None):
        """`driver` can be injected (SimulatedDriver); otherwise the real FANUC driver is created from FANUC_IP."""
        self.cfg = cfg
        if driver is None:
            if not cfg.ip:
                raise RuntimeError(
                    "FANUC_IP is not set: copy .env.example to .env and fill it in"
                )
            from fanuc.robot_control import (
                robot as FanucRobot,
            )  # lazy: only needed with the real robot

            driver = FanucRobot(cfg.ip)
        self.driver = driver

    def get_pose(self) -> SE3:
        return pose6_to_se3(self.driver.get_current_cart_pos())

    def move_to(self, T_B_G: SE3, speed: float | None = None) -> None:
        self.driver.move_to_pose(se3_to_pose6(T_B_G), speed or self.cfg.fast_speed)

    def open_gripper(self) -> None:
        sleep(self.cfg.gripper_wait_s)
        self.driver.gripper_open()
        sleep(self.cfg.gripper_wait_s)

    def close_gripper(self) -> None:
        sleep(self.cfg.gripper_wait_s)
        self.driver.gripper_close()
        sleep(self.cfg.gripper_wait_s)

    def go_home(self) -> None:
        self.driver.move_to_pose(list(self.cfg.pose_base), self.cfg.fast_speed)

    def _above(self, T: SE3, dz_mm: float) -> SE3:
        """Same orientation, straight above in the base frame (not along the tool axis)."""
        A = T.A.copy()
        A[2, 3] += dz_mm / 1000.0
        return SE3(A)

    def pick(self, T_B_G: SE3) -> None:
        """approach above (fast) -> open -> descend (slow) -> close -> retreat (slow)."""
        above = self._above(T_B_G, self.cfg.approach_height)
        log.info("pick at %s", T_B_G.t.round(3))
        self.move_to(above, self.cfg.fast_speed)
        self.open_gripper()
        self.move_to(T_B_G, self.cfg.slow_speed)
        self.close_gripper()
        self.move_to(above, self.cfg.slow_speed)

    def place(self, T_B_G: SE3) -> None:
        """approach above (fast) -> descend to `place_clearance` above the pose (slow) -> open -> retreat."""
        above = self._above(T_B_G, self.cfg.approach_height)
        log.info("place at %s", T_B_G.t.round(3))
        self.move_to(above, self.cfg.fast_speed)
        self.move_to(self._above(T_B_G, self.cfg.place_clearance), self.cfg.slow_speed)
        self.open_gripper()
        self.move_to(above, self.cfg.slow_speed)
