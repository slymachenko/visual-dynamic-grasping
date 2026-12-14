"""Entry point: builds camera, vision, robot and policy from config + data files, then runs the task.
  python scripts/run.py [--cycles N] [--seed S] [--offline]
--offline: images from data/images/scenes and a simulated robot (commands are only logged).
"""

import argparse
import logging
import random

import cv2

from visugrasp.calibration.camera_model import CameraModel
from visugrasp.config import Config
from visugrasp.hardware.camera import BaslerCamera, FolderCamera
from visugrasp.hardware.robot import Robot, SimulatedDriver
from visugrasp.objects import OBJECTS
from visugrasp.paths import BACKGROUND_PATH, SCENES_DIR
from visugrasp.perception import Perception
from visugrasp.policy import StackingPolicy
from visugrasp.vision.pose import PoseEstimator
from visugrasp.vision.segmentation import BackgroundSegmenter
from visugrasp.vision.templates import load_templates
from visugrasp.logging import setup_logger


def build_policy(cfg: Config, offline: bool, seed: int | None) -> StackingPolicy:
    model = CameraModel.from_files()
    segmenter = BackgroundSegmenter(
        model.undistort(cv2.imread(str(BACKGROUND_PATH))), cfg.segmentation
    )
    camera = FolderCamera(SCENES_DIR) if offline else BaslerCamera(cfg.camera)
    robot = Robot(cfg.robot, driver=SimulatedDriver() if offline else None)
    perception = Perception(
        camera,
        model,
        segmenter,
        load_templates(list(OBJECTS)),
        OBJECTS,
        PoseEstimator(cfg.icp),
        cfg.segmentation.min_area,
    )
    return StackingPolicy(robot, perception, random.Random(seed))


if __name__ == "__main__":
    setup_logger("run")
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--cycles", type=int, default=None, help="default: until nothing is left to do"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="seed for the random pairing"
    )
    args = parser.parse_args()

    logging.info(
        "Starting run: offline=%s, cycles=%s, seed=%s",
        args.offline,
        args.cycles,
        args.seed,
    )
    build_policy(Config(), args.offline, args.seed).run(args.cycles)
