from __future__ import annotations

import threading

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from hands import HandTracker


class CaptureWorker(QThread):
    frame_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, index: int = 0) -> None:
        super().__init__()
        self._index = index
        self._running = True
        self._ready = threading.Event()
        self._ready.set()

    def acknowledge(self) -> None:
        self._ready.set()

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def run(self) -> None:
        camera = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not camera.isOpened():
            self.failed.emit(f"Camera {self._index} could not be opened")
            return
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        tracker = HandTracker()
        try:
            while self._running:
                ok, frame = camera.read()
                if not ok:
                    self.msleep(10)
                    continue
                if not self._ready.is_set():
                    continue
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                hands = tracker.process(rgb)
                self._ready.clear()
                self.frame_ready.emit(rgb, hands)
        finally:
            tracker.close()
            camera.release()
