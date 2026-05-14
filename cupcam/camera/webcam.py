from __future__ import annotations

import cv2


class Webcam:
    """Small wrapper around OpenCV camera capture."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            raise RuntimeError(
                "Nao foi possivel acessar a camera. Verifique permissoes e se ela nao esta em uso."
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self) -> tuple[bool, object | None]:
        if self.capture is None:
            raise RuntimeError("Camera nao foi inicializada.")
        return self.capture.read()

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
        cv2.destroyAllWindows()
