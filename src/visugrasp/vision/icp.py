import numpy as np


def point_based_matching(source: np.ndarray, target: np.ndarray):
    """Best rigid transform (angle, tx, ty) for matched points (Lu & Milios)."""
    raise NotImplementedError


def icp(
    reference_points: np.ndarray,
    points: np.ndarray,
    max_iterations=100,
    distance_threshold=0.3,
    convergence_translation_threshold=1e-3,
    convergence_rotation_threshold=1e-4,
    point_pairs_threshold=10,
    verbose=False,
):
    """Returns (list of 2x3 [R|T] per iteration, aligned points)."""
    raise NotImplementedError


def external_contour_points(binary_image: np.ndarray) -> np.ndarray:
    """(x, y) points of the outer contour (holes filled first)."""
    raise NotImplementedError
