"""Which object is this blob? Hu moment distance to every template"""

import numpy as np

from visugrasp.vision.templates import Template


def classify_blob(
    blob_mask: np.ndarray, templates: dict[str, Template]
) -> tuple[str, float]:
    """Returns (best template name, distance)."""
    raise NotImplementedError
