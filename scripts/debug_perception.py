"""Debug the vision pipeline on one image, without moving the robot.
  python scripts/debug_perception.py path/to/image.bmp  # saved image
  python scripts/debug_perception.py --live  # grab from the Basler
Options: --save out.png (also write the figure), --no-show.

Panels: undistorted image | segmentation mask with the detected blobs | result: blob contour (yellow),
template moved by the estimated pose (red, should lie on the yellow), template axis (blue arrow).
Without calibration files the image is not undistorted and no robot coordinates are printed.
"""

import argparse
import cv2
import matplotlib.pyplot as plt
import numpy as np
import math


from visugrasp.calibration.camera_model import CameraModel
from visugrasp.config import Config
from visugrasp.objects import OBJECTS
from visugrasp.paths import BACKGROUND_PATH, EXTRINSICS_PATH, INTRINSICS_PATH
from visugrasp.vision.classification import classify_blob
from visugrasp.vision.icp import external_contour_points
from visugrasp.vision.pose import PoseEstimator, find_blobs, pca_pose
from visugrasp.vision.segmentation import BackgroundSegmenter
from visugrasp.vision.templates import load_templates


def template_contour_at(template, pose) -> np.ndarray:
    """Template outline moved onto the image by the estimated pose."""
    ref = pca_pose(template.mask)  # barycenter of the template (pose.x/y refers to it)
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    R = np.array([[c, -s], [s, c]])
    return (external_contour_points(template.mask) - [ref.x, ref.y]) @ R.T + [
        pose.x,
        pose.y,
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="image file; omit with --live")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--save")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if bool(args.image) == args.live:
        parser.error("give an image file or --live")

    cfg = Config()
    calibrated = INTRINSICS_PATH.exists() and EXTRINSICS_PATH.exists()
    model = CameraModel.from_files() if calibrated else None
    undistort = model.undistort if calibrated else (lambda img: img)
    if args.live:
        from visugrasp.hardware.camera import BaslerCamera

        camera = BaslerCamera(cfg.camera)
        raw = camera.grab()
        camera.close()
    else:
        raw = cv2.imread(args.image)
        if raw is None:
            parser.error(f"cannot read {args.image}")

    image = undistort(raw)
    segmenter = BackgroundSegmenter(
        undistort(cv2.imread(str(BACKGROUND_PATH))), cfg.segmentation
    )
    templates = load_templates(list(OBJECTS))
    estimator = PoseEstimator(cfg.icp)

    mask = segmenter.segment(image)
    blobs = find_blobs(mask, cfg.segmentation.min_area)
    print(f"{len(blobs)} blob(s) larger than {cfg.segmentation.min_area} px")

    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    axs[0].imshow(image[..., ::-1])
    axs[0].set_title("undistorted image")
    axs[1].imshow(mask, cmap="gray")
    axs[1].set_title("mask")
    axs[2].imshow(image[..., ::-1])
    axs[2].set_title("poses (yellow: blob, red: template at pose)")
    for ax in axs:
        ax.axis("off")

    for i, region in enumerate(blobs):
        name, score = classify_blob(region, templates)
        pose = estimator.estimate(templates[name], region)
        line = (
            f"[{i}] {name:9s} score {score:.2f}  px=({pose.x:.0f}, {pose.y:.0f})  "
            f"theta={math.degrees(pose.theta):6.1f} deg  ICP residual {pose.residual:.2f} px"
        )
        if calibrated:
            robot_mm = model.pixel_to_robot(pose.x, pose.y, OBJECTS[name].height * 1000)
            line += f"  robot=({robot_mm[0]:.1f}, {robot_mm[1]:.1f}) mm"
        print(line)

        offset = np.array([region.bbox[1], region.bbox[0]])
        blob = external_contour_points(region.image) + offset
        fit = template_contour_at(templates[name], pose)
        axs[1].text(
            region.centroid[1], region.centroid[0], str(i), color="r", fontsize=14
        )
        axs[2].plot(blob[:, 0], blob[:, 1], "y-", lw=1.5)
        axs[2].plot(fit[:, 0], fit[:, 1], "r--", lw=1)
        axs[2].arrow(
            pose.x,
            pose.y,
            60 * math.cos(pose.theta),
            60 * math.sin(pose.theta),
            color="b",
            width=2,
        )
        axs[2].text(pose.x + 10, pose.y - 10, f"{i}: {name}", color="w", fontsize=12)

    plt.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=100)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
