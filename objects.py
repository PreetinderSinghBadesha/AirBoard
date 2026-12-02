from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import pyvista as pv

KINDS = ("sphere", "cube", "cylinder", "cone", "circle", "plane", "vector", "point", "line")
DEFAULTS: dict[str, dict[str, float]] = {
    "sphere": {"r": 1.0},
    "cube": {"a": 1.5},
    "cylinder": {"r": 0.8, "h": 2.0},
    "cone": {"r": 1.0, "h": 2.0},
    "circle": {"r": 1.5},
    "plane": {"s": 4.0},
    "vector": {"l": 2.5},
    "point": {},
    "line": {"l": 4.0},
}
ALIASES = {"s": "a", "a": "s", "L": "l", "d": "l"}
LINEAR = ("vector", "line")
_ids = itertools.count(1)


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    k = 1 - c
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])


@dataclass
class SceneObject:
    kind: str
    center: np.ndarray
    dims: dict[str, float]
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    oid: int = field(default_factory=lambda: next(_ids))

    @classmethod
    def create(cls, kind: str, center: np.ndarray) -> SceneObject:
        return cls(kind, np.asarray(center, dtype=float), dict(DEFAULTS[kind]))

    @property
    def name(self) -> str:
        return f"{self.kind} {self.oid}"

    def mesh(self) -> pv.PolyData:
        d = self.dims
        if self.kind == "sphere":
            return pv.Sphere(radius=d["r"], theta_resolution=40, phi_resolution=40)
        if self.kind == "cube":
            return pv.Cube(x_length=d["a"], y_length=d["a"], z_length=d["a"])
        if self.kind == "cylinder":
            return pv.Cylinder(radius=d["r"], height=d["h"], direction=(0, 0, 1), resolution=48)
        if self.kind == "cone":
            return pv.Cone(direction=(0, 0, 1), height=d["h"], radius=d["r"], resolution=48)
        if self.kind == "circle":
            return pv.Circle(radius=d["r"], resolution=96)
        if self.kind == "plane":
            return pv.Plane(i_size=d["s"], j_size=d["s"])
        if self.kind == "vector":
            return pv.Arrow(start=(0, 0, 0), direction=(1, 0, 0), tip_length=0.2, tip_radius=0.07, shaft_radius=0.025, scale=d["l"])
        if self.kind == "line":
            return pv.Line((-d["l"] / 2, 0, 0), (d["l"] / 2, 0, 0)).tube(radius=0.04)
        return pv.Sphere(radius=0.12)

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.center
        return m

    def axis(self) -> np.ndarray:
        return self.rotation @ (np.array([1.0, 0, 0]) if self.kind in LINEAR else np.array([0, 0, 1.0]))

    def vector(self) -> np.ndarray:
        return self.axis() * self.dims.get("l", 0.0)

    def centroid(self) -> np.ndarray:
        if self.kind == "cone":
            return self.center - self.axis() * self.dims["h"] / 4
        if self.kind == "vector":
            return self.center + self.vector() / 2
        return self.center

    def scale_by(self, factor: float) -> None:
        for key, value in self.dims.items():
            self.dims[key] = float(np.clip(value * factor, 0.05, 20.0))

    def rotate(self, axis: np.ndarray, angle: float) -> None:
        self.rotation = rotation(axis, angle) @ self.rotation

    def set_dim(self, name: str, value: float) -> bool:
        key = name if name in self.dims else ALIASES.get(name)
        if key not in self.dims or value <= 0:
            return False
        self.dims[key] = value
        return True

    def to_dict(self) -> dict:
        return {"kind": self.kind, "center": self.center.tolist(), "dims": self.dims, "rotation": self.rotation.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> SceneObject:
        return cls(data["kind"], np.array(data["center"], dtype=float), dict(data["dims"]), np.array(data["rotation"], dtype=float))


def fmt(value: float) -> str:
    return f"{value:.3f}"


def fmt_vec(v: np.ndarray) -> str:
    return "(" + ", ".join(fmt(c) for c in v) + ")"


def volume_area(obj: SceneObject) -> tuple[float, float] | None:
    d = obj.dims
    if obj.kind == "sphere":
        return 4 / 3 * math.pi * d["r"] ** 3, 4 * math.pi * d["r"] ** 2
    if obj.kind == "cube":
        return d["a"] ** 3, 6 * d["a"] ** 2
    if obj.kind == "cylinder":
        return math.pi * d["r"] ** 2 * d["h"], 2 * math.pi * d["r"] * (d["r"] + d["h"])
    if obj.kind == "cone":
        return math.pi * d["r"] ** 2 * d["h"] / 3, math.pi * d["r"] * (d["r"] + math.hypot(d["r"], d["h"]))
    return None


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def measurements(obj: SceneObject, others: list[SceneObject]) -> list[tuple[str, str]]:
    d = obj.dims
    rows = [("Object", obj.name)]
    solid = volume_area(obj)
    if solid:
        rows += [("Volume", fmt(solid[0])), ("Surface area", fmt(solid[1]))]
    if obj.kind == "circle":
        rows += [("Area", fmt(math.pi * d["r"] ** 2)), ("Circumference", fmt(2 * math.pi * d["r"]))]
    if obj.kind == "plane":
        rows.append(("Area", fmt(d["s"] ** 2)))
    if obj.kind == "vector":
        rows += [("Magnitude", fmt(d["l"])), ("Components", fmt_vec(obj.vector()))]
    if obj.kind == "line":
        rows.append(("Length", fmt(d["l"])))
    if "r" in d:
        rows.append(("Radius", fmt(d["r"])))
    if "h" in d:
        rows.append(("Height", fmt(d["h"])))
    rows.append(("Centroid", fmt_vec(obj.centroid())))
    for other in others:
        rows.append((f"Distance to {other.name}", fmt(float(np.linalg.norm(other.centroid() - obj.centroid())))))
        if obj.kind in LINEAR and other.kind in LINEAR:
            rows.append((f"Angle to {other.name}", f"{angle_between(obj.axis(), other.axis()):.2f}°"))
    return rows
