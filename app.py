from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyqt6")

import io
import math
import re
import sys
import time
from pathlib import Path
from typing import Callable

import cv2
import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QCloseEvent, QImage, QKeyEvent, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMenu, QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from canvas import AirCanvas
from capture import CaptureWorker
from gestures import GestureEngine, GestureFrame, Pose
from hands import CONNECTIONS, Hand
from objects import KINDS, SceneObject, measurements
from plotter import build
from recognizer import JobThread, Recognizer
from scene import Scene
from session import Entry, Recorder, Replayer, export_pdf, load_events
from solver import Analysis, analyze

IDLE_RECOGNIZE = 1.2
GRAB_RADIUS = 0.09
DEPTH_GAIN = 1.5
SLIDER_STEPS = 1000
MATH_PARSER = MathTextParser("path")
FUNCTION_GAP = re.compile(r"(?<=[\w})])\s*\\(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|ln|log|exp)(?![A-Za-z])")
OBJECT_EQUATION = re.compile(r"^\s*([A-Za-z])\s*=\s*([-+]?\d*\.?\d+)\s*$")
BADGES = {
    Pose.NONE: "Idle",
    Pose.DRAW: "Draw",
    Pose.PALM: "Hold palm: clear",
    Pose.FIST: "Paused",
    Pose.TWO: "Swipe left: undo",
    Pose.THREE: "Hold: object menu",
    Pose.PINCH: "Pinch",
}
DARK_QSS = """
QWidget { background: #17171d; color: #e6e6ee; font-size: 13px; }
QLineEdit, QComboBox, QScrollArea { background: #1f1f27; border: 1px solid #33333f; border-radius: 4px; padding: 3px; }
QPushButton, QToolButton { background: #262631; border: 1px solid #3a3a48; border-radius: 4px; padding: 4px 10px; }
QPushButton:checked, QToolButton:checked { background: #3d5a80; }
QLabel#error { color: #ff6b6b; }
"""
LIGHT_QSS = """
QWidget { background: #f6f6f9; color: #1d1d24; font-size: 13px; }
QLineEdit, QComboBox, QScrollArea { background: #ffffff; border: 1px solid #c9c9d3; border-radius: 4px; padding: 3px; }
QPushButton, QToolButton { background: #ececf2; border: 1px solid #c4c4cf; border-radius: 4px; padding: 4px 10px; }
QPushButton:checked, QToolButton:checked { background: #a8c5e8; }
QLabel#error { color: #c62828; }
"""


def latex_pixmap(tex: str, color: str, size: int) -> QPixmap | None:
    buffer = io.BytesIO()
    text = "$" + FUNCTION_GAP.sub(r"\\,\\\1", " ".join(tex.split())) + "$"
    prop = FontProperties(size=size)
    try:
        width, height, depth, _, _ = MATH_PARSER.parse(text, dpi=72, prop=prop)
        figure = Figure(figsize=(width / 72, height / 72))
        figure.text(0, depth / height, text, fontproperties=prop, color=color)
        figure.savefig(buffer, dpi=120, format="png", transparent=True)
    except Exception:
        return None
    pixmap = QPixmap()
    pixmap.loadFromData(buffer.getvalue(), "PNG")
    return pixmap


class MathLabel(QLabel):
    def __init__(self, size: int = 15) -> None:
        super().__init__()
        self._tex = ""
        self._size = size
        self.color = "#e6e6ee"
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

    def set_tex(self, tex: str) -> None:
        self._tex = tex
        self.clear()
        pixmap = latex_pixmap(tex, self.color, self._size) if tex else None
        if pixmap is None:
            self.setText(tex)
        else:
            self.setPixmap(pixmap)

    def set_color(self, color: str) -> None:
        self.color = color
        self.set_tex(self._tex)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AirBoard")
        self.resize(1520, 940)
        self.canvas = AirCanvas()
        self.gestures = GestureEngine()
        self.recognizer = Recognizer()
        self.recognition = JobThread()
        self.solving = JobThread()
        self.recorder = Recorder()
        self.replayer = Replayer()
        self.objects: dict[int, SceneObject] = {}
        self.selected: int | None = None
        self.analysis: Analysis | None = None
        self.params: dict[str, float] = {}
        self.history: list[Entry] = []
        self.jobs: dict[int, Callable[[object, str, int], None]] = {}
        self.dark = True
        self.dirty = False
        self.recognizing = False
        self.last_draw = 0.0
        self.menu_open = False
        self.menu_index = 0
        self.menu_pinched = True
        self.grab_id: int | None = None
        self.grab_prev: tuple[tuple[float, float], float] | None = None
        self.two_prev: tuple[float, float] | None = None
        self.solve_ticket = 0
        self.recognition_ticket = 0
        self.recognized_version = 0
        self.scene = Scene(self)
        self.scene.on_pick = self.select
        self.math_labels: list[MathLabel] = []
        self.steps: list[str] = []
        self._build_ui()
        self._build_toolbar()
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance_param)
        self.recognition.done.connect(self.on_job)
        self.solving.done.connect(self.on_job)
        self.replayer.replayed.connect(self.on_replay)
        self.capture = CaptureWorker(int(os.environ.get("AIRBOARD_CAMERA", "0")))
        self.capture.frame_ready.connect(self.on_frame)
        self.capture.failed.connect(self.show_error)
        self.recognition.start()
        self.solving.start()
        self.capture.start()
        self.recognition.submit(self.recognizer.warm_up)
        self.apply_theme()

    def _build_ui(self) -> None:
        self.video = QLabel()
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setMinimumSize(480, 360)
        self.measure = QLabel()
        self.measure.setTextFormat(Qt.TextFormat.RichText)
        self.measure.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.scene.plotter, 1)
        right_layout.addWidget(self.measure)
        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.video)
        top.addWidget(right)
        top.setSizes([700, 800])

        self.latex_view = MathLabel(17)
        self.result_view = MathLabel(17)
        self.math_labels += [self.latex_view, self.result_view]
        self.editor = QLineEdit()
        self.editor.setPlaceholderText("Recognized LaTeX appears here. Edit it and press Enter to solve.")
        self.editor.returnPressed.connect(lambda: self.solve(self.editor.text()))
        solve_button = QPushButton("Solve")
        solve_button.clicked.connect(lambda: self.solve(self.editor.text()))
        recognize_button = QPushButton("Recognize")
        recognize_button.clicked.connect(self.recognize)
        self.param_box = QComboBox()
        self.param_box.currentTextChanged.connect(lambda _: self.sync_slider())
        self.param_slider = QSlider(Qt.Orientation.Horizontal)
        self.param_slider.setRange(0, SLIDER_STEPS)
        self.param_slider.valueChanged.connect(self.on_slider)
        self.param_value = QLabel("")
        self.param_value.setMinimumWidth(70)
        self.play_button = QPushButton("Animate")
        self.play_button.setCheckable(True)
        self.play_button.toggled.connect(lambda on: self.play_timer.start(33) if on else self.play_timer.stop())
        self.error = QLabel("")
        self.error.setObjectName("error")
        self.error.setWordWrap(True)
        for widget in (solve_button, recognize_button, self.param_box, self.param_slider, self.play_button):
            widget.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.steps_host = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        steps_scroll = QScrollArea()
        steps_scroll.setWidgetResizable(True)
        steps_scroll.setWidget(self.steps_host)

        bottom = QWidget()
        grid = QGridLayout(bottom)
        grid.addWidget(QLabel("LaTeX"), 0, 0)
        grid.addWidget(self.latex_view, 0, 1, 1, 3)
        grid.addWidget(QLabel("Edit"), 1, 0)
        grid.addWidget(self.editor, 1, 1)
        grid.addWidget(solve_button, 1, 2)
        grid.addWidget(recognize_button, 1, 3)
        grid.addWidget(QLabel("Result"), 2, 0)
        grid.addWidget(self.result_view, 2, 1, 1, 3)
        params_row = QHBoxLayout()
        params_row.addWidget(QLabel("Parameter"))
        params_row.addWidget(self.param_box)
        params_row.addWidget(self.param_slider, 1)
        params_row.addWidget(self.param_value)
        params_row.addWidget(self.play_button)
        grid.addLayout(params_row, 3, 0, 1, 4)
        grid.addWidget(self.error, 4, 0, 1, 4)
        grid.addWidget(steps_scroll, 0, 4, 5, 1)
        grid.setColumnStretch(1, 3)
        grid.setColumnStretch(4, 4)

        outer = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(top)
        outer.addWidget(bottom)
        outer.setSizes([640, 300])
        self.setCentralWidget(outer)
        self.set_params_enabled(False)

    def _build_toolbar(self) -> None:
        bar = self.addToolBar("AirBoard")
        bar.setMovable(False)
        add_menu = QMenu(self)
        for i, kind in enumerate(KINDS, 1):
            action = QAction(f"{i}  {kind.title()}", self)
            action.setShortcut(QKeySequence(str(i)))
            action.triggered.connect(lambda _=False, k=kind: self.add_object(k))
            add_menu.addAction(action)
            self.addAction(action)
        add_button = QToolButton()
        add_button.setText("Add object")
        add_button.setMenu(add_menu)
        add_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        bar.addWidget(add_button)
        self._action(bar, "Delete", "Delete", self.delete_selected)
        bar.addSeparator()
        self._action(bar, "Clear canvas", "C", self.clear_canvas)
        self._action(bar, "Undo stroke", "Ctrl+Z", self.undo_stroke)
        bar.addSeparator()
        for label, key, option in (("Grid", "G", "grid_on"), ("Axes", "A", "axes_on"), ("Labels", "L", "labels_on")):
            self._action(bar, label, key, lambda on, o=option: self.scene.toggle(o, on), checked=True)
        self._action(bar, "Dark", "T", self.set_dark, checked=True)
        self._action(bar, "Reset view", "R", self.scene.reset_camera)
        bar.addSeparator()
        self.record_action = self._action(bar, "Record", "Ctrl+R", self.toggle_record, checked=False)
        self._action(bar, "Replay", "Ctrl+O", self.replay)
        bar.addSeparator()
        self._action(bar, "Export PNG", "Ctrl+P", self.export_png)
        self._action(bar, "Export PDF", "Ctrl+E", self.export_pdf)

    def _action(self, bar: object, label: str, key: str, slot: Callable, checked: bool | None = None) -> QAction:
        action = QAction(label, self)
        action.setShortcut(QKeySequence(key))
        if checked is not None:
            action.setCheckable(True)
            action.setChecked(checked)
            action.toggled.connect(slot)
        else:
            action.triggered.connect(lambda _=False: slot())
        bar.addAction(action)
        return action

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.editor.hasFocus():
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.recognize()
        elif event.key() == Qt.Key.Key_Escape:
            self.menu_open = False
            self.setFocus()
        else:
            super().keyPressEvent(event)

    def on_frame(self, frame: np.ndarray, hands: list[Hand]) -> None:
        now = time.monotonic()
        gesture = self.gestures.update(hands, now)
        self.handle_events(gesture)
        if self.menu_open:
            self.handle_menu(gesture)
        else:
            self.handle_drawing(gesture, now)
            self.handle_manipulation(gesture)
        self.update_cursor(gesture)
        if self.dirty and gesture.pose not in (Pose.DRAW, Pose.FIST) and now - self.last_draw > IDLE_RECOGNIZE:
            self.recognize()
        self.render_frame(frame, gesture)
        self.capture.acknowledge()

    def handle_events(self, gesture: GestureFrame) -> None:
        if "clear" in gesture.events:
            if self.menu_open:
                self.menu_open = False
            else:
                self.clear_canvas()
        if "undo" in gesture.events:
            self.undo_stroke()
        if "menu" in gesture.events:
            self.menu_open = True
            self.menu_pinched = True

    def handle_drawing(self, gesture: GestureFrame, now: float) -> None:
        if gesture.pose is Pose.DRAW and gesture.pointer:
            self.canvas.add_point(gesture.pointer, now)
            self.last_draw = now
            self.dirty = True
            return
        stroke = self.canvas.end_stroke()
        if stroke:
            self.recorder.log("stroke", stroke)

    def handle_menu(self, gesture: GestureFrame) -> None:
        if gesture.pointer:
            self.menu_index = min(len(KINDS) - 1, max(0, int(gesture.pointer[0] * len(KINDS))))
        pinched = gesture.pose is Pose.PINCH
        if pinched and not self.menu_pinched:
            self.menu_open = False
            self.add_object(KINDS[self.menu_index])
        self.menu_pinched = pinched

    def handle_manipulation(self, gesture: GestureFrame) -> None:
        pinching = [h for h, p in zip(gesture.hands, gesture.poses) if p is Pose.PINCH]
        if len(pinching) == 2 and self.selected in self.objects:
            self.two_hand(sorted(pinching, key=lambda h: h.label))
            return
        if self.two_prev is not None:
            self.two_prev = None
            self.grab_prev = None
            self.commit_scene()
        if len(pinching) == 1 and gesture.pose is not Pose.DRAW:
            self.one_hand(pinching[0])
        elif self.grab_id is not None:
            self.grab_id = None
            self.grab_prev = None
            self.commit_scene()

    def one_hand(self, hand: Hand) -> None:
        point, size = hand.pinch_point, hand.size
        if self.grab_id is None:
            oid = self.object_near(point)
            if oid is None:
                return
            self.grab_id = oid
            self.select(oid)
        obj = self.objects.get(self.grab_id)
        if obj is None:
            self.grab_id = None
            return
        if self.grab_prev is None:
            self.grab_prev = (point, size)
            return
        (px, py), previous_size = self.grab_prev
        size = 0.7 * previous_size + 0.3 * size
        _, right, up, forward = self.scene.basis()
        width, height, depth = self.scene.extent(obj.center)
        obj.center = obj.center + right * (point[0] - px) * width - up * (point[1] - py) * height
        obj.center = obj.center + forward * (1 - size / max(previous_size, 1e-6)) * depth * DEPTH_GAIN
        self.grab_prev = (point, size)
        self.scene.upsert(obj, True, rebuild=False)
        self.update_measurements()

    def two_hand(self, hands: list[Hand]) -> None:
        obj = self.objects[self.selected]
        a = np.array(hands[0].pinch_point) * (hands[0].aspect, 1.0)
        b = np.array(hands[1].pinch_point) * (hands[1].aspect, 1.0)
        span = b - a
        distance, angle = float(np.linalg.norm(span)), math.atan2(span[1], span[0])
        if self.two_prev is not None:
            previous_distance, previous_angle = self.two_prev
            if previous_distance > 1e-3:
                obj.scale_by(distance / previous_distance)
            turn = (angle - previous_angle + math.pi) % (2 * math.pi) - math.pi
            obj.rotate(self.scene.basis()[3], turn)
            self.scene.upsert(obj, True)
            self.update_measurements()
        self.two_prev = (distance, angle)

    def object_near(self, point: tuple[float, float]) -> int | None:
        best, best_distance = None, GRAB_RADIUS
        for oid, obj in self.objects.items():
            sx, sy = self.scene.project(obj.centroid())
            distance = math.hypot(sx - point[0], sy - point[1])
            if distance < best_distance:
                best, best_distance = oid, distance
        return best

    def update_cursor(self, gesture: GestureFrame) -> None:
        if not gesture.hands or self.menu_open:
            self.scene.set_cursor(None, False)
            return
        pinching = [h for h, p in zip(gesture.hands, gesture.poses) if p is Pose.PINCH]
        point = pinching[0].pinch_point if pinching else gesture.pointer
        grabbed = self.objects.get(self.grab_id) if self.grab_id is not None else None
        anchor = grabbed.center if grabbed else np.zeros(3)
        self.scene.set_cursor(self.scene.unproject(point, anchor), grabbed is not None)

    def badge_text(self, gesture: GestureFrame) -> str:
        if self.menu_open:
            return "Menu: point, then pinch"
        if self.two_prev is not None:
            return "Scale / rotate"
        if self.grab_id is not None:
            return "Grab"
        text = BADGES[gesture.pose]
        return f"{text}  |  recognizing" if self.recognizing else text

    def render_frame(self, frame: np.ndarray, gesture: GestureFrame) -> None:
        height, width = frame.shape[:2]
        self.canvas.draw(frame)
        for hand in gesture.hands:
            pts = (hand.points[:, :2] * (width, height)).astype(int)
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (140, 140, 150), 1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pts[8]), 7, (255, 0, 110), -1, cv2.LINE_AA)
        if self.menu_open:
            self.draw_menu(frame)
        text = self.badge_text(gesture)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (10, 10), (24 + tw, 22 + th), (30, 30, 40), -1)
        cv2.putText(frame, text, (17, 16 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 214, 10), 1, cv2.LINE_AA)
        image = QImage(frame.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.video.setPixmap(pixmap)

    def draw_menu(self, frame: np.ndarray) -> None:
        width = frame.shape[1]
        tile = width / len(KINDS)
        for i, kind in enumerate(KINDS):
            x0, x1 = int(i * tile) + 2, int((i + 1) * tile) - 2
            color = (255, 183, 3) if i == self.menu_index else (40, 40, 52)
            cv2.rectangle(frame, (x0, 52), (x1, 100), color, -1)
            text_color = (20, 20, 20) if i == self.menu_index else (230, 230, 240)
            cv2.putText(frame, kind[:6], (x0 + 4, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)

    def submit(self, thread: JobThread, job: Callable[[], object], handler: Callable[[object, str, int], None]) -> int:
        ticket = thread.submit(job)
        self.jobs[ticket] = handler
        return ticket

    def on_job(self, ticket: int, result: object, error: str) -> None:
        handler = self.jobs.pop(ticket, None)
        if handler:
            handler(result, error, ticket)

    def recognize(self) -> None:
        self.dirty = False
        self.canvas.end_stroke()
        image = self.canvas.snapshot()
        if image is None:
            return
        self.recognizing = True
        self.recognized_version = self.canvas.version
        self.recognition_ticket = self.submit(self.recognition, lambda: self.recognizer.recognize(image), self.on_recognized)

    def on_recognized(self, latex: object, error: str, ticket: int) -> None:
        if ticket != self.recognition_ticket:
            return
        self.recognizing = False
        if self.canvas.version != self.recognized_version:
            return
        if error:
            self.show_error(error)
            return
        self.editor.setText(str(latex))
        self.solve(str(latex))

    def solve(self, latex: str) -> None:
        latex = latex.strip()
        if not latex:
            return
        self.show_error("")
        self.latex_view.set_tex(latex)
        self.recorder.log("equation", latex)
        if self.apply_object_equation(latex):
            return
        self.solve_ticket = self.submit(self.solving, lambda: analyze(latex), self.on_solved)

    def on_solved(self, analysis: object, error: str, ticket: int) -> None:
        if ticket != self.solve_ticket:
            return
        if error:
            self.clear_solution()
            self.show_error(error)
            return
        assert isinstance(analysis, Analysis)
        self.analysis = analysis
        self.params = {name: self.param_range(name)[0] if name == "t" else 1.0 for name in analysis.params}
        self.latex_view.set_tex(analysis.source)
        self.result_view.set_tex(analysis.result)
        self.set_steps(analysis.steps)
        self.populate_params()
        self.redraw_plot(fit=True)
        self.history.append(Entry(analysis.source, analysis.result, analysis.steps))

    def clear_solution(self) -> None:
        self.analysis = None
        self.params = {}
        self.result_view.set_tex("")
        self.set_steps([])
        self.populate_params()
        self.scene.set_plot([], fit=True)

    def apply_object_equation(self, latex: str) -> bool:
        obj = self.objects.get(self.selected) if self.selected is not None else None
        match = OBJECT_EQUATION.match(latex)
        if obj is None or match is None or not obj.set_dim(match.group(1), float(match.group(2))):
            return False
        self.scene.upsert(obj, True)
        name = obj.name.replace(" ", r"\ ")
        self.result_view.set_tex(rf"\mathrm{{{name}}}:\ {match.group(1)} = {float(match.group(2)):g}")
        self.set_steps([])
        self.update_measurements()
        self.commit_scene()
        return True

    def redraw_plot(self, fit: bool = False) -> None:
        if self.analysis is None:
            return
        try:
            layers = build(self.analysis, self.params)
        except Exception as exc:
            self.show_error(f"Plot error: {exc}")
            layers = []
        self.scene.set_plot(layers, fit)

    def set_steps(self, steps: list[str]) -> None:
        self.steps = steps
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.math_labels = [self.latex_view, self.result_view]
        for i, step in enumerate(steps, 1):
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            number = QLabel(f"{i}.")
            number.setFixedWidth(24)
            label = MathLabel(14)
            label.color = self.latex_view.color
            label.set_tex(step)
            self.math_labels.append(label)
            layout.addWidget(number)
            layout.addWidget(label, 1)
            self.steps_layout.addWidget(row)

    def param_range(self, name: str) -> tuple[float, float]:
        if self.analysis and name in self.analysis.ranges:
            return self.analysis.ranges[name]
        return (0.0, 2 * math.pi) if name == "t" else (-5.0, 5.0)

    def set_params_enabled(self, enabled: bool) -> None:
        for widget in (self.param_box, self.param_slider, self.play_button):
            widget.setEnabled(enabled)
        if not enabled:
            self.play_button.setChecked(False)
            self.param_value.setText("")

    def populate_params(self) -> None:
        self.param_box.blockSignals(True)
        self.param_box.clear()
        self.param_box.addItems(list(self.params))
        self.param_box.blockSignals(False)
        self.set_params_enabled(bool(self.params))
        self.sync_slider()

    def sync_slider(self) -> None:
        name = self.param_box.currentText()
        if name not in self.params:
            return
        low, high = self.param_range(name)
        self.param_slider.blockSignals(True)
        self.param_slider.setValue(round((self.params[name] - low) / (high - low) * SLIDER_STEPS))
        self.param_slider.blockSignals(False)
        self.param_value.setText(f"{name} = {self.params[name]:.2f}")

    def on_slider(self, position: int) -> None:
        name = self.param_box.currentText()
        if name not in self.params:
            return
        low, high = self.param_range(name)
        self.params[name] = low + (high - low) * position / SLIDER_STEPS
        self.param_value.setText(f"{name} = {self.params[name]:.2f}")
        self.redraw_plot()

    def advance_param(self) -> None:
        self.param_slider.setValue((self.param_slider.value() + 4) % (SLIDER_STEPS + 1))

    def spawn_point(self) -> np.ndarray:
        n = len(self.objects)
        return np.zeros(3) if n == 0 else np.array([3 * math.cos(n * 2.4), 3 * math.sin(n * 2.4), 0.0])

    def add_object(self, kind: str) -> None:
        obj = SceneObject.create(kind, self.spawn_point())
        self.objects[obj.oid] = obj
        self.scene.upsert(obj, False)
        self.select(obj.oid)
        self.commit_scene()

    def select(self, oid: int | None) -> None:
        self.selected = oid if oid in self.objects else None
        for obj in self.objects.values():
            self.scene.upsert(obj, obj.oid == self.selected, rebuild=False)
        self.update_measurements()

    def delete_selected(self) -> None:
        if self.selected is None:
            return
        self.objects.pop(self.selected, None)
        self.scene.remove(self.selected)
        self.selected = None
        self.update_measurements()
        self.commit_scene()

    def update_measurements(self) -> None:
        obj = self.objects.get(self.selected) if self.selected is not None else None
        if obj is None:
            self.measure.setText("")
            return
        others = [o for o in self.objects.values() if o.oid != obj.oid]
        rows = "".join(f"<tr><td><b>{k}</b></td><td>&nbsp;&nbsp;{v}</td></tr>" for k, v in measurements(obj, others))
        self.measure.setText(f"<table>{rows}</table>")

    def commit_scene(self) -> None:
        self.scene.set_object_labels(list(self.objects.values()))
        self.recorder.log("scene", [o.to_dict() for o in self.objects.values()])

    def restore_scene(self, data: list[dict]) -> None:
        for oid in list(self.objects):
            self.scene.remove(oid)
        self.objects = {}
        for item in data:
            obj = SceneObject.from_dict(item)
            self.objects[obj.oid] = obj
            self.scene.upsert(obj, False)
        self.selected = None
        self.update_measurements()
        self.scene.set_object_labels(list(self.objects.values()))

    def clear_canvas(self) -> None:
        self.canvas.clear()
        self.dirty = False
        self.recorder.log("clear", None)

    def undo_stroke(self) -> None:
        self.canvas.undo()
        self.dirty = not self.canvas.empty
        self.recorder.log("undo", None)

    def show_error(self, message: str) -> None:
        self.error.setText(message.splitlines()[0][:400] if message else "")

    def set_dark(self, dark: bool) -> None:
        self.dark = dark
        self.apply_theme()

    def apply_theme(self) -> None:
        self.setStyleSheet(DARK_QSS if self.dark else LIGHT_QSS)
        color = "#e6e6ee" if self.dark else "#1d1d24"
        for label in self.math_labels:
            label.set_color(color)
        self.scene.toggle("dark", self.dark)

    def toggle_record(self, on: bool) -> None:
        if on:
            self.recorder.start()
            self.recorder.log("clear", None)
            for stroke in self.canvas.strokes:
                self.recorder.log("stroke", stroke)
            self.recorder.log("scene", [o.to_dict() for o in self.objects.values()])
            return
        self.recorder.stop()
        path, _ = QFileDialog.getSaveFileName(self, "Save session", "session.airboard.json", "AirBoard session (*.json)")
        if path:
            self.recorder.save(path)

    def replay(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Replay session", "", "AirBoard session (*.json)")
        if not path:
            return
        try:
            events = load_events(path)
        except Exception as exc:
            self.show_error(f"Could not load session: {exc}")
            return
        self.canvas.clear()
        self.restore_scene([])
        self.replayer.play(events)

    def on_replay(self, kind: str, data: object) -> None:
        if kind == "stroke":
            self.canvas.add_stroke(data)
        elif kind == "clear":
            self.canvas.clear()
        elif kind == "undo":
            self.canvas.undo()
        elif kind == "equation":
            self.editor.setText(str(data))
            self.solve(str(data))
        elif kind == "scene":
            self.restore_scene(data)

    def export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export scene", "airboard.png", "PNG image (*.png)")
        if path:
            self.scene.save_png(path)

    def export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export session", "airboard.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            export_pdf(path, self.scene.image(), self.history)
        except Exception as exc:
            self.show_error(f"PDF export failed: {exc}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.play_timer.stop()
        self.replayer.stop()
        self.capture.stop()
        self.recognition.stop()
        self.solving.stop()
        self.scene.close()
        super().closeEvent(event)


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def main() -> None:
    load_env(Path(__file__).resolve().parent / ".env")
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
