from __future__ import annotations

import math

import cv2
import numpy as np

Point = tuple[float, float]
INK = (76, 201, 240)
CORE = (255, 255, 255)


def smoothing(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff: float = 1.5, beta: float = 8.0, d_cutoff: float = 1.0) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._value: np.ndarray | None = None
        self._velocity = np.zeros(2)
        self._time = 0.0

    def __call__(self, value: np.ndarray, now: float) -> np.ndarray:
        if self._value is None:
            self._value, self._time = value, now
            return value
        dt = max(now - self._time, 1e-3)
        a_d = smoothing(dt, self._d_cutoff)
        self._velocity = a_d * (value - self._value) / dt + (1 - a_d) * self._velocity
        a = smoothing(dt, self._min_cutoff + self._beta * float(np.linalg.norm(self._velocity)))
        self._value = a * value + (1 - a) * self._value
        self._time = now
        return self._value


class AirCanvas:
    def __init__(self, aspect: float = 4 / 3) -> None:
        self.strokes: list[list[Point]] = []
        self.version = 0
        self._aspect = aspect
        self._active = False
        self._filter = OneEuro()

    @property
    def empty(self) -> bool:
        return not self.strokes

    def add_point(self, point: Point, now: float) -> None:
        smoothed = self._filter(np.array(point, dtype=float), now)
        if not self._active:
            self.strokes.append([])
            self._active = True
        self.strokes[-1].append((float(smoothed[0]), float(smoothed[1])))
        self.version += 1

    def add_stroke(self, points: list[Point]) -> None:
        self.end_stroke()
        self.strokes.append([(float(x), float(y)) for x, y in points])
        self.version += 1

    def end_stroke(self) -> list[Point] | None:
        if not self._active:
            return None
        self._active = False
        self._filter.reset()
        if len(self.strokes[-1]) < 2:
            self.strokes.pop()
            return None
        return self.strokes[-1]

    def undo(self) -> None:
        self.end_stroke()
        if self.strokes:
            self.strokes.pop()
            self.version += 1

    def clear(self) -> None:
        self._active = False
        self._filter.reset()
        self.strokes.clear()
        self.version += 1

    def draw(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        scale = np.array([width, height])
        lines = [np.round(np.array(s) * scale).astype(np.int32) for s in self.strokes if len(s) > 1]
        if not lines:
            return
        overlay = frame.copy()
        cv2.polylines(overlay, lines, False, INK, 9, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.polylines(frame, lines, False, CORE, 2, cv2.LINE_AA)

    def snapshot(self, target_height: int = 160, max_width: int = 1400, pad: int = 28, thickness: int = 5) -> np.ndarray | None:
        strokes = [np.array(s) * (self._aspect, 1.0) for s in self.strokes if len(s) > 1]
        if not strokes:
            return None
        points = np.concatenate(strokes)
        low, high = points.min(axis=0), points.max(axis=0)
        span = np.maximum(high - low, 1e-3)
        scale = min((target_height - 2 * pad) / span[1], (max_width - 2 * pad) / span[0])
        width = int(span[0] * scale) + 2 * pad
        height = int(span[1] * scale) + 2 * pad
        image = np.full((height, width, 3), 255, dtype=np.uint8)
        lines = [np.round((s - low) * scale + pad).astype(np.int32) for s in strokes]
        cv2.polylines(image, lines, False, (0, 0, 0), thickness, cv2.LINE_AA)
        return image
