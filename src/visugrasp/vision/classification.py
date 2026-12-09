"""Which object is this blob? Hu moment distance plus area ratio against every template.

Hu moments are scale invariant, so two round objects of different size look identical to them. The camera is fixed, so the area ratio separates them.
"""

import numpy as np

from visugrasp.vision.templates import Template


def hu_distance(hu_a: np.ndarray, hu_b: np.ndarray) -> float:
    """Relative Euclidean distance of the raw Hu vectors"""
    return float(np.linalg.norm(hu_a - hu_b) / np.linalg.norm(hu_a))


def classify_blob(region, templates: dict[str, Template]) -> tuple[str, float]:
    """region: skimage regionprops entry. Returns (best template name, score), lower score is better."""
    scores = {
        name: hu_distance(t.hu, region.moments_hu) + abs(np.log(region.area / t.area))
        for name, t in templates.items()
    }
    best = min(scores, key=scores.get)
    return best, scores[best]
