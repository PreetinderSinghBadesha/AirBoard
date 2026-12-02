from __future__ import annotations

from dataclasses import dataclass

import mediapipe as mp
import numpy as np

CONNECTIONS: tuple[tuple[int, int], ...] = tuple(sorted(mp.solutions.hands.HAND_CONNECTIONS))


@dataclass(frozen=True)
class Hand:
    points: np.ndarray
    label: str
    aspect: float

    def xy(self, index: int) -> np.ndarray:
        return np.array([self.points[index, 0] * self.aspect, self.points[index, 1]])

    def dist(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.xy(a) - self.xy(b)))

    @property
    def size(self) -> float:
        return self.dist(0, 9)

    def tip(self, index: int = 8) -> tuple[float, float]:
        return float(self.points[index, 0]), float(self.points[index, 1])

    @property
    def pinch_point(self) -> tuple[float, float]:
        mid = (self.points[4, :2] + self.points[8, :2]) / 2
        return float(mid[0]), float(mid[1])


class HandTracker:
    def __init__(self) -> None:
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )

    def process(self, rgb: np.ndarray) -> list[Hand]:
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks:
            return []
        aspect = rgb.shape[1] / rgb.shape[0]
        hands = []
        for landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            points = np.array([(p.x, p.y, p.z) for p in landmarks.landmark], dtype=np.float32)
            hands.append(Hand(points, handedness.classification[0].label, aspect))
        return hands

    def close(self) -> None:
        self._hands.close()
