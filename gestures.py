from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from hands import Hand

HOLD_SECONDS = 0.5
SWIPE_DISTANCE = 0.18
SWIPE_WINDOW = 0.45
SWIPE_COOLDOWN = 0.8
STABLE_FRAMES = 2
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))


class Pose(Enum):
    NONE = "Idle"
    DRAW = "Draw"
    PALM = "Palm"
    FIST = "Pause"
    TWO = "Two fingers"
    THREE = "Three fingers"
    PINCH = "Pinch"


@dataclass
class GestureFrame:
    pose: Pose
    hands: list[Hand]
    poses: list[Pose]
    pointer: tuple[float, float] | None
    events: set[str] = field(default_factory=set)


def extended(hand: Hand, tip: int, pip: int) -> bool:
    return hand.dist(0, tip) > 1.15 * hand.dist(0, pip)


def classify(hand: Hand) -> Pose:
    size = hand.size
    if size < 1e-4:
        return Pose.NONE
    if hand.dist(4, 8) < 0.3 * size and hand.dist(0, 8) > 0.95 * size:
        return Pose.PINCH
    index, middle, ring, pinky = (extended(hand, tip, pip) for tip, pip in FINGERS)
    if index and not (middle or ring or pinky):
        return Pose.DRAW
    if index and middle and not (ring or pinky):
        return Pose.TWO
    if index and middle and ring and not pinky:
        return Pose.THREE
    if index and middle and ring and pinky:
        return Pose.PALM
    if not (index or middle or ring or pinky):
        return Pose.FIST
    return Pose.NONE


class GestureEngine:
    def __init__(self) -> None:
        self._pose = Pose.NONE
        self._candidate = Pose.NONE
        self._count = 0
        self._since = 0.0
        self._fired = False
        self._track: deque[tuple[float, float]] = deque()
        self._cooldown = 0.0

    def update(self, hands: list[Hand], now: float) -> GestureFrame:
        poses = [classify(hand) for hand in hands]
        primary = next((i for i, pose in enumerate(poses) if pose is Pose.DRAW), 0)
        hand = hands[primary] if hands else None
        pose = self._settle(poses[primary] if hands else Pose.NONE, now)
        events = self._holds(pose, now) | self._swipe(pose, hand, now)
        pointer = hand.tip() if hand else None
        return GestureFrame(pose, hands, poses, pointer, events)

    def _settle(self, raw: Pose, now: float) -> Pose:
        if raw is self._pose:
            self._count = 0
            return self._pose
        if raw is self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = raw, 1
        if self._count >= STABLE_FRAMES:
            self._pose, self._since, self._fired, self._count = raw, now, False, 0
        return self._pose

    def _holds(self, pose: Pose, now: float) -> set[str]:
        event = {Pose.PALM: "clear", Pose.THREE: "menu"}.get(pose)
        if event is None or self._fired or now - self._since < HOLD_SECONDS:
            return set()
        self._fired = True
        return {event}

    def _swipe(self, pose: Pose, hand: Hand | None, now: float) -> set[str]:
        if pose is not Pose.TWO or hand is None:
            self._track.clear()
            return set()
        x = float(hand.points[8, 0] + hand.points[12, 0]) / 2
        self._track.append((now, x))
        while now - self._track[0][0] > SWIPE_WINDOW:
            self._track.popleft()
        if now < self._cooldown or self._track[0][1] - x < SWIPE_DISTANCE:
            return set()
        self._cooldown = now + SWIPE_COOLDOWN
        self._track.clear()
        return {"undo"}
