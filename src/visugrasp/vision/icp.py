import numpy as np
import math
from scipy import ndimage
from skimage import measure
from sklearn.neighbors import NearestNeighbors


def point_based_matching(source, target):
    """Best rigid transform (rotation angle, tx, ty) that maps the matched points `source` onto `target`.

    Closed-form least-squares solution from F. Lu and E. Milios,
    "Robot Pose Estimation in Unknown Environments by Matching 2D Range Scans".
    """
    if len(source) == 0:
        return None, None, None

    x_mean, y_mean = source.mean(axis=0)
    xp_mean, yp_mean = target.mean(axis=0)
    dx, dy = source[:, 0] - x_mean, source[:, 1] - y_mean
    dxp, dyp = target[:, 0] - xp_mean, target[:, 1] - yp_mean

    s_x_xp, s_y_yp = np.sum(dx * dxp), np.sum(dy * dyp)
    s_x_yp, s_y_xp = np.sum(dx * dyp), np.sum(dy * dxp)

    rot_angle = math.atan2(s_x_yp - s_y_xp, s_x_xp + s_y_yp)
    translation_x = xp_mean - (
        x_mean * math.cos(rot_angle) - y_mean * math.sin(rot_angle)
    )
    translation_y = yp_mean - (
        x_mean * math.sin(rot_angle) + y_mean * math.cos(rot_angle)
    )
    return rot_angle, translation_x, translation_y


def icp(
    reference_points,
    points,
    max_iterations=100,
    distance_threshold=0.3,
    convergence_translation_threshold=1e-3,
    convergence_rotation_threshold=1e-4,
    point_pairs_threshold=10,
    verbose=False,
):
    """Align `points` (M x 2) to `reference_points` (N x 2) with ICP.

    :return: the transformation history as a list of 2x3 [R | T] arrays (one per iteration) and the aligned points (M x 2)
    """
    transformation_history = []

    nbrs = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(reference_points)

    for iter_num in range(max_iterations):
        if verbose:
            print("------ iteration", iter_num, "------")

        distances, indices = nbrs.kneighbors(points)
        mask = distances[:, 0] < distance_threshold
        source = points[mask]
        target = reference_points[indices[mask, 0]]

        if verbose:
            print("number of pairs found:", len(source))
        if len(source) < point_pairs_threshold:
            if verbose:
                print("No better solution can be found (very few point pairs)!")
            break

        rot_angle, translation_x, translation_y = point_based_matching(source, target)
        if rot_angle is None:
            if verbose:
                print("No better solution can be found!")
            break
        if verbose:
            print("Rotation:", math.degrees(rot_angle), "degrees")
            print("Translation:", translation_x, translation_y)

        c, s = math.cos(rot_angle), math.sin(rot_angle)
        rot = np.array([[c, -s], [s, c]])
        points = points @ rot.T + np.array([translation_x, translation_y])

        transformation_history.append(
            np.hstack((rot, np.array([[translation_x], [translation_y]])))
        )

        if (
            abs(rot_angle) < convergence_rotation_threshold
            and abs(translation_x) < convergence_translation_threshold
            and abs(translation_y) < convergence_translation_threshold
        ):
            if verbose:
                print("Converged!")
            break

    return transformation_history, points


def external_contour_points(binary_image):
    """Return the (x, y) points of the outer contours of a binary image.

    Equivalent of cv2.findContours(..., cv2.RETR_EXTERNAL, ...): holes are filled first
    so that only outer boundaries are found, and the image is padded so that contours
    touching the border are closed. find_contours returns (row, col) = (y, x).
    """
    filled = ndimage.binary_fill_holes(binary_image)
    padded = np.pad(filled, 1).astype(float)
    contours = measure.find_contours(padded, level=0.5)
    points = np.vstack(contours) - 1
    return points[:, ::-1].astype(np.float32)
