"""Camera interface. Everything downstream only sees `Camera.grab()` (BGR uint8 image)."""

from abc import ABC, abstractmethod
from itertools import cycle
from pathlib import Path

import numpy as np
import cv2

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
        from pypylon import pylon

        self._pylon = pylon
        self.cfg = cfg
        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()
        if not devices:
            raise RuntimeError(
                "No camera found! Check the cable and that Pylon Viewer is closed."
            )
        self.camera = pylon.InstantCamera(factory.CreateDevice(devices[0]))
        self.camera.Open()
        self.camera.PixelFormat.Value = "RGB8"
        self.camera.Width.Value = cfg.width
        self.camera.Height.Value = cfg.height
        self.camera.ExposureTime.Value = cfg.exposure_us

    def grab(self) -> np.ndarray:
        self.camera.StartGrabbingMax(1)
        result = self.camera.RetrieveResult(
            self.cfg.timeout_ms, self._pylon.TimeoutHandling_ThrowException
        )
        try:
            if not result.GrabSucceeded():
                raise RuntimeError(f"Grab failed: {result.ErrorDescription}")
            return cv2.cvtColor(result.Array, cv2.COLOR_RGB2BGR)
        finally:
            result.Release()
            self.camera.StopGrabbing()

    def close(self) -> None:
        self.camera.Close()


class FolderCamera(Camera):
    """Offline stand-in: returns the images of a folder one after the other (development without hardware)"""

    def __init__(self, folder: Path):
        files = sorted(
            p
            for p in Path(folder).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".bmp"}
        )
        if not files:
            raise FileNotFoundError(f"No images in {folder}")
        self._files = cycle(files)

    def grab(self) -> np.ndarray:
        return cv2.imread(str(next(self._files)))
