from __future__ import annotations

import itertools
import math
from typing import Callable

import numpy as np
import pyvista as pv
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkPropPicker

from objects import SceneObject
from plotter import Layer

BOX = 6.0
VIEW_DIRECTION = np.array([16.0, -18.0, 12.0]) / np.linalg.norm([16.0, -18.0, 12.0])
FLAT_DIRECTION = np.array([0.3, -0.45, 1.0]) / np.linalg.norm([0.3, -0.45, 1.0])
FIT_MARGIN = 1.08
DEFAULT_BOUNDS = np.array([[-BOX, BOX]] * 3)
OBJECT_COLOR = "#c9d1d9"
SELECTED_COLOR = "#ffb703"
CURSOR_IDLE = "#ff006e"
CURSOR_GRAB = "#ffd60a"
AXIS_COLORS = {"x": "#ef476f", "y": "#06d6a0", "z": "#118ab2"}
FLAT_KINDS = ("plane", "circle")


def fitted_bounds(layers: list[Layer]) -> np.ndarray:
    bounds = DEFAULT_BOUNDS.copy()
    for layer in layers:
        if layer.mesh.n_points:
            box = np.array(layer.mesh.bounds).reshape(3, 2)
            bounds[:, 0] = np.minimum(bounds[:, 0], box[:, 0])
            bounds[:, 1] = np.maximum(bounds[:, 1], box[:, 1])
    return np.column_stack([np.floor(bounds[:, 0]), np.ceil(bounds[:, 1])])


def is_flat(layers: list[Layer]) -> bool:
    boxes = [np.array(layer.mesh.bounds).reshape(3, 2) for layer in layers if layer.mesh.n_points]
    if not boxes:
        return False
    low = np.min([b[:, 0] for b in boxes], axis=0)
    high = np.max([b[:, 1] for b in boxes], axis=0)
    span = high - low
    return bool(span[2] <= 0.04 * max(span[0], span[1]) + 1.0)


def unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-9 else v


class Scene:
    def __init__(self, parent: QWidget) -> None:
        self.plotter = QtInteractor(parent)
        self.plotter.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.on_pick: Callable[[int | None], None] = lambda oid: None
        self.dark = True
        self.grid_on = True
        self.axes_on = True
        self.labels_on = True
        self._plots: list[str] = []
        self._actors: dict[int, object] = {}
        self._labels: tuple[list[np.ndarray], list[str]] = ([], [])
        self._press: tuple[int, int] | None = None
        self.bounds = DEFAULT_BOUNDS.copy()
        self.flat = False
        self.plotter.add_axes()
        self._cursor = self.plotter.add_mesh(pv.Sphere(radius=0.18), color=CURSOR_IDLE, name="cursor", pickable=False, reset_camera=False)
        self._cursor.SetVisibility(False)
        interactor = self.plotter.iren.interactor
        interactor.AddObserver("LeftButtonPressEvent", self._on_press)
        interactor.AddObserver("LeftButtonReleaseEvent", self._on_release)
        self.apply_theme()
        self.reset_camera()

    @property
    def text_color(self) -> str:
        return "#d8d8e0" if self.dark else "#22222a"

    def apply_theme(self) -> None:
        self.plotter.set_background("#121218" if self.dark else "#f4f4f8")
        self._draw_grid()
        self._draw_axes()
        self._draw_labels()
        self.plotter.render()

    def toggle(self, option: str, value: bool) -> None:
        setattr(self, option, value)
        self.apply_theme()

    def reset_camera(self) -> None:
        center = self.bounds.mean(axis=1)
        direction, up = (FLAT_DIRECTION, np.array([0.0, 1.0, 0.0])) if self.flat else (VIEW_DIRECTION, np.array([0.0, 0.0, 1.0]))
        right = unit(np.cross(-direction, up))
        screen_up = np.cross(right, -direction)
        corners = np.array(list(itertools.product(*self.bounds))) - center
        half_width = float(np.abs(corners @ right).max())
        half_height = float(np.abs(corners @ screen_up).max())
        half_depth = float(np.abs(corners @ direction).max())
        tan_half = math.tan(math.radians(self.plotter.camera.view_angle) / 2)
        width, height = self.plotter.renderer.GetSize()
        aspect = width / height if width and height else 4 / 3
        distance = max(half_height / tan_half, half_width / (tan_half * aspect)) * FIT_MARGIN + half_depth
        self.plotter.camera_position = [tuple(center + direction * distance), tuple(center), tuple(screen_up)]
        self._cursor.SetScale(max(1.0, float(np.ptp(self.bounds, axis=1).max() / np.ptp(DEFAULT_BOUNDS, axis=1).max())))
        self.plotter.render()

    def fit(self, layers: list[Layer]) -> None:
        self.bounds = fitted_bounds(layers)
        self.flat = is_flat(layers)
        self._draw_grid()
        self._draw_axes()
        self._draw_labels()
        self.reset_camera()

    def _draw_grid(self) -> None:
        self.plotter.remove_bounds_axes()
        if self.grid_on:
            self.plotter.show_grid(bounds=tuple(self.bounds.ravel()), color=self.text_color, font_size=9)

    def _draw_axes(self) -> None:
        for i, axis in enumerate("xyz"):
            name = f"axis:{axis}"
            if self.axes_on:
                start, end = np.zeros(3), np.zeros(3)
                start[i], end[i] = self.bounds[i]
                line = pv.Line(start, end)
                self.plotter.add_mesh(line, color=AXIS_COLORS[axis], line_width=3, name=name, pickable=False, reset_camera=False)
            else:
                self.plotter.remove_actor(name, render=False)

    def _draw_labels(self) -> None:
        points, names = list(self._labels[0]), list(self._labels[1])
        if self.axes_on:
            gap = 0.05 * float(np.ptp(self.bounds, axis=1).max())
            points += [np.eye(3)[i] * (self.bounds[i, 1] + gap) for i in range(3)]
            names += ["x", "y", "z"]
        if not self.labels_on or not points:
            self.plotter.remove_actor("labels", render=False)
            return
        self.plotter.add_point_labels(
            np.array(points), names, name="labels", text_color=self.text_color, font_size=13,
            shape=None, show_points=False, always_visible=True, reset_camera=False,
        )

    def set_object_labels(self, objects: list[SceneObject]) -> None:
        self._labels = ([o.centroid() for o in objects], [o.name for o in objects])
        self._draw_labels()
        self.plotter.render()

    def set_plot(self, layers: list[Layer], fit: bool = False) -> None:
        for name in self._plots:
            self.plotter.remove_actor(name, render=False)
        self._plots = []
        for i, layer in enumerate(layers):
            name = f"plot:{i}"
            self.plotter.add_mesh(layer.mesh, name=name, pickable=False, reset_camera=False, **layer.style)
            self._plots.append(name)
        if fit:
            self.fit(layers)
        self.plotter.render()

    def upsert(self, obj: SceneObject, selected: bool, rebuild: bool = True) -> None:
        actor = self._actors.get(obj.oid)
        if rebuild or actor is None:
            actor = self.plotter.add_mesh(
                obj.mesh(), name=f"obj:{obj.oid}", color=OBJECT_COLOR, smooth_shading=True,
                show_edges=obj.kind in FLAT_KINDS, opacity=0.92, reset_camera=False,
            )
            self._actors[obj.oid] = actor
        actor.user_matrix = obj.matrix()
        actor.GetProperty().SetColor(pv.Color(SELECTED_COLOR if selected else OBJECT_COLOR).float_rgb)
        self.plotter.render()

    def remove(self, oid: int) -> None:
        if self._actors.pop(oid, None) is not None:
            self.plotter.remove_actor(f"obj:{oid}")

    def set_cursor(self, point: np.ndarray | None, grabbing: bool) -> None:
        if point is None:
            if self._cursor.GetVisibility():
                self._cursor.SetVisibility(False)
                self.plotter.render()
            return
        self._cursor.SetVisibility(True)
        self._cursor.SetPosition(*point)
        self._cursor.GetProperty().SetColor(pv.Color(CURSOR_GRAB if grabbing else CURSOR_IDLE).float_rgb)
        self.plotter.render()

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        camera = self.plotter.camera
        position = np.array(camera.position, dtype=float)
        forward = unit(np.array(camera.focal_point, dtype=float) - position)
        right = unit(np.cross(forward, np.array(camera.up, dtype=float)))
        return position, right, np.cross(right, forward), forward

    def extent(self, point: np.ndarray) -> tuple[float, float, float]:
        position, _, _, forward = self.basis()
        depth = max(float(np.dot(point - position, forward)), 0.1)
        height = 2 * depth * math.tan(math.radians(self.plotter.camera.view_angle) / 2)
        width, pixels_high = self.plotter.renderer.GetSize()
        return height * width / max(pixels_high, 1), height, depth

    def unproject(self, point: tuple[float, float], anchor: np.ndarray) -> np.ndarray:
        position, right, up, forward = self.basis()
        width, height, depth = self.extent(anchor)
        return position + forward * depth + right * (point[0] - 0.5) * width + up * (0.5 - point[1]) * height

    def project(self, point: np.ndarray) -> tuple[float, float]:
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        x, y, _ = renderer.GetDisplayPoint()
        width, height = renderer.GetSize()
        return x / max(width, 1), 1 - y / max(height, 1)

    def image(self) -> np.ndarray:
        return self.plotter.screenshot(return_img=True)

    def save_png(self, path: str) -> None:
        self.plotter.screenshot(path)

    def close(self) -> None:
        self.plotter.close()

    def _on_press(self, caller: object, _event: str) -> None:
        self._press = caller.GetEventPosition()

    def _on_release(self, caller: object, _event: str) -> None:
        if self._press is None:
            return
        x, y = caller.GetEventPosition()
        px, py = self._press
        self._press = None
        if abs(x - px) + abs(y - py) > 4:
            return
        picker = vtkPropPicker()
        picker.Pick(x, y, 0, self.plotter.renderer)
        actor = picker.GetActor()
        self.on_pick(next((oid for oid, a in self._actors.items() if actor is not None and a is actor), None))
