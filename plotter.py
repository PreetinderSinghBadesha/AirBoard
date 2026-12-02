from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
import pyvista as pv
import sympy as sp

from solver import Analysis, PlotSpec, T, X, Y, Z

LIMIT = 12.0
BOX = 6.0
COLORS = ("#4cc9f0", "#f72585", "#ffd166", "#06d6a0", "#b388ff", "#ff9f1c")
MARKER = "#ff006e"
MAX_SPAN = 60.0


@dataclass
class Layer:
    mesh: pv.DataSet
    style: dict = field(default_factory=dict)


@lru_cache(maxsize=512)
def compiled(expr: sp.Basic, symbols: tuple[sp.Symbol, ...]) -> Callable:
    return sp.lambdify(symbols, expr, modules="numpy")


def evaluate(expr: sp.Basic, axes: tuple[sp.Symbol, ...], arrays: tuple, params: dict[str, float], shape: tuple) -> np.ndarray:
    names = tuple(sorted(n for n in params if sp.Symbol(n) not in axes))
    function = compiled(sp.sympify(expr), tuple(axes) + tuple(sp.Symbol(n) for n in names))
    with np.errstate(all="ignore"):
        raw = np.asarray(function(*arrays, *(params[n] for n in names)), dtype=complex)
    real = np.where(np.abs(raw.imag) < 1e-9, raw.real, np.nan)
    return np.array(np.broadcast_to(real, shape), dtype=float)


def scalar(expr: sp.Basic, params: dict[str, float]) -> float:
    return float(evaluate(expr, (), (), params, ()))


def window(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -LIMIT, LIMIT
    low, high = (float(v) for v in np.percentile(finite, [5, 95]))
    pad = 0.25 * max(high - low, 2.0)
    middle = float(np.median(finite))
    return max(low - pad, middle - MAX_SPAN / 2), min(high + pad, middle + MAX_SPAN / 2)


def inside(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    return np.isfinite(values) & (values >= bounds[0]) & (values <= bounds[1])


def polyline(points: np.ndarray, mask: np.ndarray, values: np.ndarray | None = None, jump: float = LIMIT) -> pv.PolyData | None:
    index = np.flatnonzero(mask)
    if index.size < 2:
        return None
    cut = np.diff(index) > 1
    if values is not None:
        cut |= np.abs(np.diff(values[index])) > jump * 0.8
    runs = [r for r in np.split(index, np.flatnonzero(cut) + 1) if r.size > 1]
    if not runs:
        return None
    cells = np.concatenate([np.concatenate(([r.size], r)) for r in runs])
    return pv.PolyData(points, lines=cells)


def ribbon(line: pv.PolyData, color: str) -> list[Layer]:
    xmin, xmax, ymin, ymax, _, _ = line.bounds
    depth = max(0.8, 0.03 * max(xmax - xmin, ymax - ymin))
    band = line.extrude((0, 0, depth), capping=False).translate((0, 0, -depth / 2), inplace=False)
    return [Layer(band, dict(color=color, opacity=0.5, smooth_shading=True)), Layer(line, dict(color=color, line_width=4))]


def curve(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    x = np.linspace(*spec.domain, 800)
    y = evaluate(spec.exprs[0], (X,), (x,), params, x.shape)
    low, high = window(y)
    mask = inside(y, (low, high))
    safe = np.where(mask, y, 0.0)
    line = polyline(np.column_stack([x, safe, np.zeros_like(x)]), mask, safe, high - low)
    return ribbon(line, color) if line is not None else []


def surface(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    axis = np.linspace(-BOX, BOX, 120)
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    zz = evaluate(spec.exprs[0], (X, Y), (xx, yy), params, xx.shape)
    mask = inside(zz, window(zz))
    if not mask.any():
        return []
    safe = np.where(mask, zz, 0.0)
    grid = pv.StructuredGrid(xx, yy, safe)
    grid["z"] = safe.ravel(order="F")
    mesh = grid if mask.all() else grid.extract_points(np.flatnonzero(mask.ravel(order="F")), adjacent_cells=False)
    return [Layer(mesh, dict(scalars="z", cmap="viridis", opacity=0.85, smooth_shading=True, show_scalar_bar=False))]


def parametric(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    t = np.linspace(*spec.domain, 1000)
    points = np.column_stack([evaluate(e, (T,), (t,), params, t.shape) for e in spec.exprs])
    mask = np.all([inside(points[:, i], window(points[:, i])) for i in range(3)], axis=0)
    line = polyline(np.where(mask[:, None], points, 0.0), mask)
    layers = [Layer(line.tube(radius=0.06), dict(color=color, smooth_shading=True))] if line is not None else []
    now = np.array(params.get("t", spec.domain[0]))
    head = np.array([float(evaluate(e, (T,), (now,), params, ())) for e in spec.exprs])
    if np.isfinite(head).all():
        layers.append(Layer(pv.Sphere(radius=0.25, center=head), dict(color=MARKER, smooth_shading=True)))
    return layers


def implicit3d(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    n = 70
    step = 2 * BOX / (n - 1)
    grid = pv.ImageData(dimensions=(n, n, n), spacing=(step, step, step), origin=(-BOX, -BOX, -BOX))
    p = grid.points
    values = evaluate(spec.exprs[0], (X, Y, Z), (p[:, 0], p[:, 1], p[:, 2]), params, (p.shape[0],))
    grid["F"] = np.nan_to_num(values, nan=1e6, posinf=1e6, neginf=-1e6)
    shell = grid.contour([0.0], scalars="F")
    return [Layer(shell, dict(color=color, opacity=0.6, smooth_shading=True))] if shell.n_points else []


def implicit2d(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    n = 400
    step = 2 * BOX / (n - 1)
    grid = pv.ImageData(dimensions=(n, n, 1), spacing=(step, step, 1.0), origin=(-BOX, -BOX, 0.0))
    p = grid.points
    values = evaluate(spec.exprs[0], (X, Y), (p[:, 0], p[:, 1]), params, (p.shape[0],))
    grid["F"] = np.nan_to_num(values, nan=1e6, posinf=1e6, neginf=-1e6)
    lines = grid.contour([0.0], scalars="F")
    return ribbon(lines, color) if lines.n_points else []


def area(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    low, high = scalar(spec.exprs[1], params), scalar(spec.exprs[2], params)
    if not (np.isfinite(low) and np.isfinite(high)) or low == high:
        return []
    x = np.linspace(max(low, -LIMIT), min(high, LIMIT), 240)
    raw = evaluate(spec.exprs[0], (X,), (x,), params, x.shape)
    y = np.clip(np.nan_to_num(raw), *window(raw))
    xs = np.column_stack([x, x])
    ys = np.column_stack([np.zeros_like(y), y])
    strip = pv.StructuredGrid(xs, ys, np.zeros_like(xs))
    return [Layer(strip, dict(color=color, opacity=0.45))]


def revolve(spec: PlotSpec, params: dict[str, float], color: str) -> list[Layer]:
    low, high = scalar(spec.exprs[1], params), scalar(spec.exprs[2], params)
    if not (np.isfinite(low) and np.isfinite(high)) or low == high:
        return []
    x = np.linspace(low, high, 160)
    raw = np.abs(evaluate(spec.exprs[0], (X,), (x,), params, x.shape))
    radius = np.clip(np.nan_to_num(raw), 0, window(raw)[1])
    theta = np.linspace(0, 2 * np.pi, 72)
    xs = np.repeat(x[:, None], theta.size, axis=1)
    solid = pv.StructuredGrid(xs, radius[:, None] * np.cos(theta), radius[:, None] * np.sin(theta))
    return [Layer(solid, dict(color=color, opacity=0.6, smooth_shading=True))]


BUILDERS: dict[str, Callable[[PlotSpec, dict[str, float], str], list[Layer]]] = {
    "curve": curve,
    "surface": surface,
    "parametric": parametric,
    "implicit3d": implicit3d,
    "implicit2d": implicit2d,
    "area": area,
    "revolve": revolve,
}


def marker(point: tuple, params: dict[str, float]) -> np.ndarray | None:
    try:
        coords = np.array([scalar(c, params) for c in point])
    except Exception:
        return None
    return coords if np.isfinite(coords).all() and np.abs(coords).max() < MAX_SPAN * 4 else None


def build(analysis: Analysis, params: dict[str, float]) -> list[Layer]:
    layers: list[Layer] = []
    for i, spec in enumerate(analysis.plots):
        layers += BUILDERS[spec.kind](spec, params, COLORS[i % len(COLORS)])
    markers = [m for m in (marker(p, params) for p in analysis.points) if m is not None]
    if markers:
        layers.append(Layer(pv.PolyData(np.array(markers)), dict(color=MARKER, render_points_as_spheres=True, point_size=16)))
    return layers
