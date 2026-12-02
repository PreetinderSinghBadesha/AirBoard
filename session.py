from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.mathtext import MathTextParser
from PyQt6.QtCore import QObject, QTimer, pyqtSignal

A4 = (8.27, 11.69)
LINE_HEIGHT = 0.032
_parser = MathTextParser("path")


@dataclass
class Entry:
    latex: str
    result: str
    steps: list[str]


class Recorder:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.active = False
        self._start = 0.0

    def start(self) -> None:
        self.events = []
        self.active = True
        self._start = time.monotonic()

    def stop(self) -> None:
        self.active = False

    def log(self, kind: str, data: object) -> None:
        if self.active:
            self.events.append({"t": round(time.monotonic() - self._start, 3), "kind": kind, "data": data})

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"version": 1, "events": self.events}, handle)


def load_events(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["events"]


class Replayer(QObject):
    replayed = pyqtSignal(str, object)

    def __init__(self) -> None:
        super().__init__()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fire)
        self._events: list[dict] = []
        self._index = 0
        self._start = 0.0

    def play(self, events: list[dict]) -> None:
        self._events, self._index, self._start = events, 0, time.monotonic()
        self._schedule()

    def stop(self) -> None:
        self._timer.stop()
        self._events = []

    def _schedule(self) -> None:
        if self._index >= len(self._events):
            return
        delay = self._events[self._index]["t"] - (time.monotonic() - self._start)
        self._timer.start(max(0, int(delay * 1000)))

    def _fire(self) -> None:
        item = self._events[self._index]
        self._index += 1
        self.replayed.emit(item["kind"], item["data"])
        self._schedule()


def math_text(tex: str) -> str:
    candidate = f"${tex}$"
    try:
        _parser.parse(candidate)
    except Exception:
        return tex.replace("$", r"\$")
    return candidate


def lines_for(entry: Entry, number: int) -> list[tuple[str, float, str]]:
    lines = [(f"{number}.  " + math_text(entry.latex), 14, "bold"), ("Result:  " + math_text(entry.result), 12, "normal")]
    lines += [(f"   {i}.  " + math_text(step), 11, "normal") for i, step in enumerate(entry.steps, 1)]
    return lines + [("", 11, "normal")]


def export_pdf(path: str, image: np.ndarray | None, entries: list[Entry]) -> None:
    with PdfPages(path) as pdf:
        cover = Figure(figsize=A4)
        cover.text(0.06, 0.95, "AirBoard session", fontsize=22, weight="bold")
        if image is not None:
            axes = cover.add_axes((0.06, 0.35, 0.88, 0.56))
            axes.imshow(image)
            axes.axis("off")
        pdf.savefig(cover)
        page, y = None, 0.0
        for number, entry in enumerate(entries, 1):
            for text, size, weight in lines_for(entry, number):
                if page is None or y < 0.05:
                    if page is not None:
                        pdf.savefig(page)
                    page, y = Figure(figsize=A4), 0.95
                page.text(0.06, y, text, fontsize=size, weight=weight)
                y -= LINE_HEIGHT * size / 11
        if page is not None:
            pdf.savefig(page)
