from __future__ import annotations

import base64
import itertools
import json
import os
import queue
import re
import urllib.error
import urllib.request
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image
from PyQt6.QtCore import QThread, pyqtSignal

from solver import validate

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemma-3-12b-it"
PROMPT = (
    "The image shows handwritten mathematics drawn with a finger, black strokes on white. "
    "Transcribe it into a single LaTeX string. Output only the LaTeX with no delimiters, "
    "no code fences and no explanation. Use \\frac, ^, _, \\sqrt, \\int, \\lim, \\frac{d}{dx} "
    "where appropriate. Separate multiple equations with \\\\. "
    "A caret ^ drawn between symbols means a superscript, so x ^ 2 is x^2. "
    "Write named functions with a backslash (\\sin, \\cos, \\tan, \\ln, \\log, \\exp) and Greek letters "
    "as commands (\\pi, \\theta), never as plain letters or Unicode symbols. "
    "If a word such as revolve is written, keep it as plain text."
)
NO_KEY = "Set OPENROUTER_API_KEY to use OpenRouter recognition"
NO_KEY_HINT = "Set OPENROUTER_API_KEY for reliable handwriting recognition, or type the equation in the Edit box."
_tickets = itertools.count(1)


class RecognitionError(RuntimeError):
    pass


class OfflineError(RecognitionError):
    pass


def normalize(text: str) -> str:
    text = re.sub(r"^```(?:latex|tex)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    for wrapper in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if text.startswith(wrapper[0]) and text.endswith(wrapper[1]) and len(text) > len(wrapper[0]) + len(wrapper[1]):
            text = text[len(wrapper[0]) : -len(wrapper[1])]
    return " ".join(text.split())


class Recognizer:
    def __init__(self) -> None:
        self.backend = os.environ.get("AIRBOARD_BACKEND", "auto").lower()
        self._model: Any = None
        self._local_error: str | None = None

    @property
    def _remote_first(self) -> bool:
        return self.backend != "pix2tex" and bool(os.environ.get("OPENROUTER_API_KEY"))

    def warm_up(self) -> None:
        if self.backend == "pix2tex" or (self.backend == "auto" and not self._remote_first):
            self._load()

    def _load(self) -> Any:
        if self._model is None and self._local_error is None:
            try:
                from pix2tex.cli import LatexOCR

                self._model = LatexOCR()
            except Exception as exc:
                self._local_error = f"pix2tex unavailable: {exc}"
        return self._model

    def recognize(self, image: np.ndarray) -> str:
        offline = ""
        if self._remote_first:
            try:
                return self._remote(image)
            except OfflineError as exc:
                if self.backend == "openrouter":
                    raise
                offline = f"{exc}. "
        elif self.backend == "openrouter":
            raise RecognitionError(NO_KEY)
        local = self._local(image)
        if local is None:
            raise RecognitionError(offline + (self._local_error or NO_KEY))
        if validate(local):
            return local
        hint = offline or NO_KEY_HINT
        raise RecognitionError(f"pix2tex read the strokes as {local}, which is not valid maths. {hint}")

    def _local(self, image: np.ndarray) -> str | None:
        model = self._load()
        if model is None:
            return None
        return normalize(model(Image.fromarray(image))) or None

    def _remote(self, image: np.ndarray) -> str:
        ok, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RecognitionError("Could not encode the canvas image")
        payload = {
            "model": os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
            "temperature": 0,
            "max_tokens": 300,
            "reasoning": {"enabled": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()}},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            OPENROUTER_URL,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                "Content-Type": "application/json",
                "X-Title": "AirBoard",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RecognitionError(f"OpenRouter {exc.code}: {exc.read().decode(errors='replace')[:200]}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise OfflineError(f"OpenRouter unreachable: {getattr(exc, 'reason', exc)}") from exc
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        latex = normalize(content)
        if not latex:
            raise RecognitionError(data.get("error", {}).get("message", "OpenRouter returned no LaTeX"))
        return latex


class JobThread(QThread):
    done = pyqtSignal(int, object, str)

    def __init__(self) -> None:
        super().__init__()
        self._queue: queue.Queue[tuple[int, Callable[[], object]] | None] = queue.Queue()

    def submit(self, job: Callable[[], object]) -> int:
        ticket = next(_tickets)
        self._queue.put((ticket, job))
        return ticket

    def stop(self) -> None:
        self._queue.put(None)
        self.wait(3000)

    def run(self) -> None:
        while (item := self._queue.get()) is not None:
            ticket, job = item
            try:
                self.done.emit(ticket, job(), "")
            except Exception as exc:
                self.done.emit(ticket, None, str(exc).strip() or type(exc).__name__)
