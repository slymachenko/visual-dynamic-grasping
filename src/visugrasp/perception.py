"""Image -> list of objects with pose in the robot base frame."""

import math
from dataclasses import dataclass

import numpy as np
from spatialmath import SE3

from visugrasp.calibration.camera_model import CameraModel
from visugrasp.hardware.camera import Camera
from visugrasp.objects.base import GraspableObject
from visugrasp.vision.classification import classify_blob
from visugrasp.vision.pose import Pose2D, PoseEstimator, find_blobs
from visugrasp.vision.segmentation import BackgroundSegmenter
from visugrasp.vision.templates import Template


@dataclass
class DetectedObject:
    obj: GraspableObject
    T_B_O: SE3  # object pose in robot base frame (origin on the table, z up), metres
    residual: float  # ICP contour residual [px]


class Perception:
    def __init__(
        self,
        camera: Camera,
        camera_model: CameraModel,
        segmenter: BackgroundSegmenter,
        templates: dict[str, Template],
        objects: dict[str, GraspableObject],
        estimator: PoseEstimator,
        min_area: int = 1000,
    ):
        self.camera, self.model, self.segmenter = camera, camera_model, segmenter
        self.templates, self.objects, self.estimator = templates, objects, estimator
        self.min_area = min_area

    def detect(self) -> list[DetectedObject]:
        """grab -> undistort -> segment -> blobs -> classify -> ICP pose -> robot frame."""
        image = self.model.undistort(self.camera.grab())
        mask = self.segmenter.segment(image)
        detections = []
        for region in find_blobs(mask, self.min_area):
            name, _ = classify_blob(region, self.templates)
            pose = self.estimator.estimate(self.templates[name], region)
            obj = self.objects[name]
            detections.append(
                DetectedObject(obj, self._to_robot(obj, pose), pose.residual)
            )
        return detections

    def _to_robot(self, obj: GraspableObject, pose: Pose2D) -> SE3:
        """The visible outline is the object's top, so the pixel is projected onto the plane `height` above
        the table; the object origin is the point of the table below it. Assumes robot z points up.
        """
        height_mm = obj.height * 1000
        p = self.model.pixel_to_robot(pose.x, pose.y, height=height_mm)  # [mm]

        if obj.symmetric:
            yaw = 0.0
        else:
            # image direction of the template axis -> yaw in the robot frame
            R_rc = self.model.extr.T_rc[:3, :3]
            v = R_rc @ np.array([math.cos(pose.theta), math.sin(pose.theta), 0.0])
            yaw = math.atan2(v[1], v[0])
        return SE3(p[0] / 1000, p[1] / 1000, (p[2] - height_mm) / 1000) * SE3.Rz(yaw)
