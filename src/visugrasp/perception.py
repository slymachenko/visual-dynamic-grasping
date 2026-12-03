"""Image -> list of objects with pose in the robot base frame."""

from dataclasses import dataclass

from spatialmath import SE3

from visugrasp.calibration.camera_model import CameraModel
from visugrasp.hardware.camera import Camera
from visugrasp.objects.base import GraspableObject
from visugrasp.vision.pose import PoseEstimator
from visugrasp.vision.segmentation import BackgroundSegmenter
from visugrasp.vision.templates import Template


@dataclass
class DetectedObject:
    obj: GraspableObject
    T_B_O: SE3  # object pose in robot base frame


class Perception:
    def __init__(
        self,
        camera: Camera,
        camera_model: CameraModel,
        segmenter: BackgroundSegmenter,
        templates: dict[str, Template],
        objects: dict[str, GraspableObject],
        estimator: PoseEstimator,
    ):
        self.camera, self.model, self.segmenter = camera, camera_model, segmenter
        self.templates, self.objects, self.estimator = templates, objects, estimator

    def detect(self) -> list[DetectedObject]:
        """grab -> undistort -> segment -> find_blobs -> classify -> PoseEstimator -> pixel_to_robot -> SE3."""
        raise NotImplementedError
