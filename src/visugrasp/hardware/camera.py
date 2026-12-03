"""Camera interface. Everything downstream only sees `Camera.grab()` (BGR uint8 image)."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from visugrasp.config import CameraConfig


class Camera(ABC):
    @abstractmethod
    def grab(self) -> np.ndarray:
        """Return one BGR image."""

    def close(self) -> None:
        pass


class BaslerCamera(Camera):
    """Wraps open_camera() / grab_image()"""

    def __init__(self, cfg: CameraConfig = CameraConfig()):
        raise NotImplementedError

    def grab(self) -> np.ndarray:
        raise NotImplementedError


class FolderCamera(Camera):
    """Offline stand-in: returns the images of a folder one after the other (development without hardware)."""

    def __init__(self, folder: Path):
        raise NotImplementedError

    def grab(self) -> np.ndarray:
        raise NotImplementedError
