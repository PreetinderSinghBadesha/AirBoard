from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, is_dataclass
from itertools import combinations

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.integrals.manualintegrate import integral_steps as rule_tree
from sympy.parsing.latex import parse_latex

X, Y, Z, T = sp.symbols("x y z t")
AXES = frozenset({X, Y, Z})
FUNCTIONS = {
    "sin", "cos", "tan", "sec", "csc", "cot", "ln", "log", "exp", "sqrt",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "lim", "int", "pi",
}
REPLACEMENTS = (
    (r"\displaystyle", ""), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"), (r"\mathrm{d}", "d"),
    (r"\left.", ""), (r"\right.", ""), (r"\rightarrow", r"\to"), (r"\,", " "), (r"\;", " "),
    (r"\:", " "), (r"\!", ""), (r"\qquad", " "), (r"\quad", " "), ("&", ""),
)
UNICODE = (
    ("π", r"\pi "), ("θ", r"\theta "), ("α", r"\alpha "), ("β", r"\beta "), ("λ", r"\lambda "),
    ("∞", r"\infty "), ("×", r"\times "), ("·", r"\cdot "), ("÷", r"\div "), ("−", "-"),
    ("≤", r"\leq "), ("≥", r"\geq "), ("≠", r"\neq "), ("²", "^{2}"), ("³", "^{3}"), ("√", r"\sqrt "),
    ("∫", r"\int "),
)
BARE_NAMES = (
    "arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|ln|log|exp|lim|pi|theta|alpha|beta|lambda|infty"
)
MAX_RULE_STEPS = 6
SEP = r",\ "


@dataclass
class PlotSpec:
    kind: str
    exprs: tuple[sp.Basic, ...]
    domain: tuple[float, float] = (-6.0, 6.0)


@dataclass
class Analysis:
    source: str
    result: str
    steps: list[str] = field(default_factory=list)
    plots: list[PlotSpec] = field(default_factory=list)
    points: list[tuple[sp.Basic, sp.Basic, sp.Basic]] = field(default_factory=list)
    params: list[str] = field(default_factory=list)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class Parsed:
    kind: str
    items: list[sp.Basic]


def tex(expr: sp.Basic) -> str:
    return sp.latex(expr).replace(r"\limits", "")


def paren(expr: sp.Basic) -> str:
    return rf"\left({tex(expr)}\right)"


def clean(latex: str) -> str:
    text = latex.strip().strip("$").strip()
    for old, new in UNICODE + REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r"\\(?:begin|end)\{[a-zA-Z*]+\}(?:\{[^}]*\})?", " ", text)
    text = re.sub(
        r"\\(?:mathrm|text|operatorname|mathit)\{\s*([A-Za-z]+)\s*\}",
        lambda m: "\\" + m.group(1) if m.group(1) in FUNCTIONS else m.group(1),
        text,
    )
    text = re.sub(r"(?<![A-Za-z])\\?sqrt\s*\(([^()]*)\)", r"\\sqrt{\1}", text)
    text = re.sub(r"\\sqrt\s+(\d+(?:\.\d+)?|[A-Za-z])", r"\\sqrt{\1}", text)
    text = re.sub(rf"(?<![\\A-Za-z])({BARE_NAMES})(?![A-Za-z])", r"\\\1", text)
    text = re.sub(r"\\(?:left|right)(?=[()\[\]|]|\\[{}])", "", text)
    return text.strip().rstrip(".,;").strip()


def graph_variable(expr: sp.Basic) -> sp.Basic:
    if isinstance(expr, AppliedUndef) and expr.args == (X,):
        return Y
    if isinstance(expr, AppliedUndef) and set(expr.args) == {X, Y}:
        return Z
    return expr


def parse(text: str) -> sp.Basic:
    expr = parse_latex(text).subs({sp.Symbol("e"): sp.E, sp.Symbol("pi"): sp.pi})
    if isinstance(expr, sp.Equality):
        expr = sp.Eq(graph_variable(expr.lhs), expr.rhs, evaluate=False)
    unknown = sorted({str(f.func) for f in expr.atoms(AppliedUndef)})
    if unknown:
        raise ValueError(
            f"Unknown function {', '.join(unknown)}( ). Write functions as \\sin, \\cos, \\ln, or use f(x) = ... only on the left"
        )
    return expr


def split_top(text: str, separators: tuple[str, ...]) -> list[str]:
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        char = text[i]
        if char in "({[":
            depth += 1
        elif char in ")}]":
            depth -= 1
        elif depth == 0:
            separator = next((s for s in separators if text.startswith(s, i)), None)
            if separator:
                parts.append(text[start:i])
                i += len(separator)
                start = i
                continue
        i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def enclosed(text: str) -> bool:
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for i, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if depth == 0 and i < len(text) - 1:
            return False
    return True


def tuple_items(text: str) -> list[sp.Basic] | None:
    sides = split_top(text, ("=",))
    body = sides[-1] if len(sides) <= 2 else ""
    if not enclosed(body):
        return None
    parts = split_top(body[1:-1], (",",))
    if len(parts) not in (2, 3):
        return None
    exprs = [parse(p) for p in parts]
    if any(isinstance(e, sp.Equality) for e in exprs) or not any(e.has(T) for e in exprs):
        return None
    return exprs + [sp.Integer(0)] * (3 - len(exprs))


def revolve_items(text: str) -> list[sp.Basic]:
    text = text.strip(" :")
    match = re.search(r"\s+from\s+(.+?)\s+to\s+(.+)$", text)
    if match:
        head, low, high = text[: match.start()], match.group(1), match.group(2)
    else:
        parts = split_top(text, (",",))
        head = parts[0]
        low, high = (parts[1], parts[2]) if len(parts) >= 3 else ("0", "2")
    curve = parse(head)
    if isinstance(curve, sp.Equality):
        curve = curve.lhs if curve.rhs == Y else curve.rhs
    return [curve, parse(low), parse(high)]


def parse_input(latex: str) -> Parsed:
    text = clean(latex)
    if not text:
        raise ValueError("Nothing to parse")
    if re.search(r"revolve", text, re.IGNORECASE):
        return Parsed("revolve", revolve_items(re.sub(r"\\?revolve", " ", text, flags=re.IGNORECASE)))
    parts = split_top(text, ("\\\\", ";"))
    if len(parts) == 1:
        commas = split_top(text, (",",))
        if len(commas) > 1 and all("=" in c for c in commas):
            parts = commas
    if len(parts) > 1:
        return Parsed("system", [parse(p) for p in parts])
    items = tuple_items(text)
    if items:
        return Parsed("parametric", items)
    return Parsed("single", [parse(text)])


def validate(latex: str) -> bool:
    try:
        parse_input(latex)
    except Exception:
        return False
    return True


def free_params(exprs: list[sp.Basic]) -> list[str]:
    return sorted({s.name for e in exprs for s in sp.sympify(e).free_symbols if s not in AXES})


def make(source: str, result: str, steps: list[str], plots: list[PlotSpec], points: list, exprs: list[sp.Basic], ranges: dict | None = None) -> Analysis:
    return Analysis(source, result, steps, plots, points, free_params(exprs), ranges or {})


def roots(expr: sp.Basic, var: sp.Symbol) -> list[sp.Basic]:
    try:
        found = sp.solve(expr, var)
    except Exception:
        return []
    return [r for r in found[:8] if r.is_real is not False] if isinstance(found, list) else []


def approximation(values: list[sp.Basic]) -> str | None:
    if not values or all(v.free_symbols or v.is_Rational for v in values):
        return None
    return r",\ ".join(tex(sp.N(v, 6)) for v in values)


def univariate(expr: sp.Basic) -> bool:
    return expr.free_symbols & AXES <= {X}


def analyze(latex: str) -> Analysis:
    parsed = parse_input(latex)
    if parsed.kind == "system":
        return system(parsed.items)
    if parsed.kind == "parametric":
        return parametric(parsed.items)
    if parsed.kind == "revolve":
        return revolve(*parsed.items)
    return single(parsed.items[0])


def single(expr: sp.Basic) -> Analysis:
    if isinstance(expr, sp.logic.boolalg.BooleanAtom):
        return make(tex(expr), tex(expr), [], [], [], [])
    if isinstance(expr, sp.Equality):
        return equation(expr)
    if isinstance(expr, sp.Rel):
        return inequality(expr)
    if expr.has(sp.Integral, sp.Derivative, sp.Limit):
        return calculus(expr)
    return expression(expr)


def equation(eq: sp.Equality) -> Analysis:
    lhs, rhs = eq.lhs, eq.rhs
    if eq.has(sp.Integral, sp.Derivative, sp.Limit):
        lhs, rhs = lhs.doit(), rhs.doit()
    if rhs in (Y, Z) and lhs not in (Y, Z):
        lhs, rhs = rhs, lhs
    axes = (lhs.free_symbols | rhs.free_symbols) & AXES
    if lhs == Y and not rhs.free_symbols & {Y, Z}:
        return curve(rhs)
    if lhs == Z and Z not in rhs.free_symbols:
        return surface(rhs)
    if Z in axes:
        return implicit3d(lhs - rhs)
    if axes == {X, Y}:
        return implicit2d(lhs - rhs)
    return algebraic(lhs, rhs)


def inequality(rel: sp.Rel) -> Analysis:
    free = sorted(rel.free_symbols, key=str)
    if not free:
        return make(tex(rel), tex(sp.simplify(rel)), [], [], [], [])
    if len(free) > 1:
        raise ValueError("Inequalities can use only one variable, for example x^2 > 4")
    var = free[0]
    solution = sp.reduce_inequalities(rel, var)
    return make(tex(rel), tex(solution), [tex(rel), tex(solution)], [], [], [rel])


def curve(f: sp.Basic) -> Analysis:
    f = sp.simplify(f)
    steps = [rf"y = {tex(f)}"]
    zeros = roots(f, X) if f.has(X) else []
    if zeros:
        steps.append(rf"\mathrm{{x\ intercepts:}}\ x = {SEP.join(tex(r) for r in zeros)}")
    y0 = sp.simplify(f.subs(X, 0))
    steps.append(rf"\mathrm{{y\ intercept:}}\ y = {tex(y0)}")
    if f.has(X):
        steps.append(rf"\frac{{dy}}{{dx}} = {tex(sp.simplify(sp.diff(f, X)))}")
    points = [(r, 0, 0) for r in zeros] + [(0, y0, 0)]
    return make(rf"y = {tex(f)}", rf"y = {tex(f)}", steps, [PlotSpec("curve", (f,))], points, [f])


def surface(f: sp.Basic) -> Analysis:
    f = sp.simplify(f)
    fx, fy = sp.diff(f, X), sp.diff(f, Y)
    steps = [
        rf"z = {tex(f)}",
        rf"\frac{{\partial z}}{{\partial x}} = {tex(fx)}",
        rf"\frac{{\partial z}}{{\partial y}} = {tex(fy)}",
    ]
    points = []
    try:
        critical = sp.solve([fx, fy], [X, Y], dict=True)[:6] if f.has(X, Y) else []
    except Exception:
        critical = []
    for c in critical:
        if X not in c or Y not in c:
            continue
        hessian = sp.simplify((sp.diff(f, X, 2) * sp.diff(f, Y, 2) - sp.diff(f, X, Y) ** 2).subs(c))
        fxx = sp.simplify(sp.diff(f, X, 2).subs(c))
        kind = "saddle" if hessian.is_negative else "minimum" if hessian.is_positive and fxx.is_positive else "maximum" if hessian.is_positive and fxx.is_negative else "critical"
        value = sp.simplify(f.subs(c))
        steps.append(rf"\mathrm{{{kind}\ at}}\ ({tex(c[X])},\ {tex(c[Y])},\ {tex(value)})")
        points.append((c[X], c[Y], value))
    return make(rf"z = {tex(f)}", rf"z = {tex(f)}", steps, [PlotSpec("surface", (f,))], points, [f])


def quadric(expr: sp.Basic, variables: tuple[sp.Symbol, ...]) -> tuple[list[sp.Basic], sp.Basic] | None:
    try:
        poly = sp.Poly(expr, *variables)
    except Exception:
        return None
    if poly.total_degree() != 2:
        return None
    lead = poly.coeff_monomial(variables[0] ** 2)
    if lead == 0 or any(poly.coeff_monomial(v**2) != lead for v in variables):
        return None
    if any(poly.coeff_monomial(u * v) != 0 for u, v in combinations(variables, 2)):
        return None
    center = [sp.simplify(-poly.coeff_monomial(v) / (2 * lead)) for v in variables]
    radius_sq = sp.simplify(sum(c**2 for c in center) - poly.coeff_monomial(1) / lead)
    return center, radius_sq


def implicit3d(expr: sp.Basic) -> Analysis:
    expr = sp.expand(expr)
    source = rf"{tex(expr)} = 0"
    steps = [source]
    points = []
    found = quadric(expr, (X, Y, Z))
    if found:
        center, radius_sq = found
        radius = sp.powdenest(sp.sqrt(radius_sq), force=True)
        steps += [
            rf"\mathrm{{Sphere\ centre}}\ ({SEP.join(tex(c) for c in center)})",
            rf"r = {tex(radius)}",
            rf"V = \frac{{4}}{{3}}\pi r^3 = {tex(sp.simplify(sp.Rational(4, 3) * sp.pi * radius**3))}",
            rf"A = 4\pi r^2 = {tex(sp.simplify(4 * sp.pi * radius_sq))}",
        ]
        result = rf"\mathrm{{sphere}},\ r = {tex(radius)}"
        points.append(tuple(center))
    else:
        solved = roots(expr, Z)
        steps += [rf"z = {tex(s)}" for s in solved]
        result = source
    return make(source, result, steps, [PlotSpec("implicit3d", (expr,))], points, [expr])


def implicit2d(expr: sp.Basic) -> Analysis:
    expr = sp.expand(expr)
    source = rf"{tex(expr)} = 0"
    steps = [source]
    points = []
    found = quadric(expr, (X, Y))
    if found:
        center, radius_sq = found
        radius = sp.powdenest(sp.sqrt(radius_sq), force=True)
        steps += [
            rf"\mathrm{{Circle\ centre}}\ ({tex(center[0])},\ {tex(center[1])})",
            rf"r = {tex(radius)}",
            rf"A = \pi r^2 = {tex(sp.simplify(sp.pi * radius_sq))}",
            rf"C = 2\pi r = {tex(sp.simplify(2 * sp.pi * radius))}",
        ]
        result = rf"\mathrm{{circle}},\ r = {tex(radius)}"
        points.append((center[0], center[1], 0))
    else:
        solved = roots(expr, Y)
        steps += [rf"y = {tex(s)}" for s in solved]
        result = r",\ ".join(rf"y = {tex(s)}" for s in solved) or source
    return make(source, result, steps, [PlotSpec("implicit2d", (expr,))], points, [expr])


def algebraic(lhs: sp.Basic, rhs: sp.Basic) -> Analysis:
    expr = sp.expand(lhs - rhs)
    source = tex(sp.Eq(lhs, rhs, evaluate=False))
    free = sorted(expr.free_symbols, key=str)
    if not free:
        verdict = r"\mathrm{True}" if sp.simplify(expr) == 0 else r"\mathrm{False}"
        return make(source, verdict, [source, rf"{tex(expr)} = 0"], [], [], [])
    var = next((v for v in (X, Y, Z) if v in free), free[0])
    steps = [source, rf"{tex(expr)} = 0"]
    factored = sp.factor(expr)
    if factored != expr:
        steps.append(rf"{tex(factored)} = 0")
    solutions = sp.solve(expr, var)
    listed = r",\ ".join(tex(s) for s in solutions)
    result = rf"{tex(var)} = {listed}" if solutions else r"\mathrm{No\ solution}"
    steps.append(result)
    approx = approximation(solutions)
    if approx:
        steps.append(rf"{tex(var)} \approx {approx}")
    plot_expr = expr.subs(var, X) if X not in free or var == X else None
    plots, points = [], []
    if plot_expr is not None and univariate(plot_expr):
        plots.append(PlotSpec("curve", (plot_expr,)))
        points = [(s, 0, 0) for s in solutions if s.is_real is not False]
    return make(source, result, steps, plots, points, [plot_expr if plot_expr is not None else expr])


def expression(expr: sp.Basic) -> Analysis:
    simplified = sp.simplify(expr)
    steps, seen = [tex(expr)], {tex(expr)}
    for label, form in (("Expand", sp.expand(expr)), ("Factor", sp.factor(expr)), ("Simplify", simplified)):
        if tex(form) not in seen:
            seen.add(tex(form))
            steps.append(rf"\mathrm{{{label}:}}\ {tex(form)}")
    approx = approximation([simplified])
    if approx and not simplified.free_symbols:
        steps.append(rf"\approx {approx}")
    axes = simplified.free_symbols & AXES
    plots = []
    if axes == {X}:
        plots.append(PlotSpec("curve", (simplified,)))
    elif axes == {X, Y}:
        plots.append(PlotSpec("surface", (simplified,)))
    return make(tex(expr), tex(simplified), steps, plots, [], [simplified])


def rule_children(rule: object) -> list[object]:
    if not is_dataclass(rule):
        return []
    found = []
    for item in fields(rule):
        value = getattr(rule, item.name)
        if is_dataclass(value):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            found += [v for v in value if is_dataclass(v)]
    return found


def rule_name(rule: object) -> str:
    name = type(rule).__name__.removesuffix("Rule")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", r"\\ ", name) + r"\ rule"


def rule_steps(f: sp.Basic, var: sp.Symbol) -> list[str]:
    try:
        root = rule_tree(f, var)
    except Exception:
        return []
    steps: list[str] = []
    seen: set[sp.Basic] = set()
    pending = [root]
    while pending and len(steps) < MAX_RULE_STEPS:
        rule = pending.pop(0)
        integrand = getattr(rule, "integrand", None)
        if integrand is not None and integrand not in seen and type(rule).__name__ != "DontKnowRule":
            seen.add(integrand)
            try:
                anti = rule.eval()
            except Exception:
                anti = None
            if anti is not None:
                variable = getattr(rule, "variable", var)
                steps.append(rf"\mathrm{{{rule_name(rule)}:}}\ \int {tex(integrand)}\,d{tex(variable)} = {tex(anti)}")
        pending += rule_children(rule)
    return steps


def derivative_steps(d: sp.Derivative) -> list[str]:
    value = sp.simplify(d.doit())
    if len(d.variable_count) != 1 or d.variable_count[0][1] != 1:
        return [rf"{tex(d)} = {tex(value)}"]
    f, var = d.expr, d.variables[0]
    steps = [tex(d)]
    if isinstance(f, sp.Add):
        terms = [sp.Derivative(t, var) for t in f.args]
        steps.append(r"\mathrm{Sum\ rule:}\ " + " + ".join(tex(t) for t in terms))
        steps.append(" + ".join(paren(t.doit()) for t in terms))
    elif isinstance(f, sp.Mul) and sum(a.has(var) for a in f.args) > 1:
        u = next(a for a in f.args if a.has(var))
        w = sp.simplify(f / u)
        steps.append(rf"\mathrm{{Product\ rule:}}\ u = {tex(u)},\ v = {tex(w)}")
        steps.append(rf"u'v + uv' = {paren(sp.diff(u, var))}{paren(w)} + {paren(u)}{paren(sp.diff(w, var))}")
    elif isinstance(f, (sp.Pow, sp.Function)):
        inner = f.base if isinstance(f, sp.Pow) else f.args[0]
        if inner != var and inner.has(var):
            steps.append(rf"\mathrm{{Chain\ rule:}}\ u = {tex(inner)},\ \frac{{du}}{{d{tex(var)}}} = {tex(sp.diff(inner, var))}")
    steps.append(rf"= {tex(value)}")
    return steps


def integral_steps(integral: sp.Integral) -> list[str]:
    value = sp.simplify(integral.doit())
    if len(integral.limits) != 1:
        return [rf"{tex(integral)} = {tex(value)}"]
    limit = integral.limits[0]
    var, f = limit[0], integral.function
    steps = [tex(integral)] + rule_steps(f, var)
    antiderivative = sp.simplify(sp.integrate(f, var))
    steps.append(rf"\int {tex(f)}\,d{tex(var)} = {tex(antiderivative)} + C")
    if len(limit) == 3:
        steps.append(rf"\left[{tex(antiderivative)}\right]_{{{tex(limit[1])}}}^{{{tex(limit[2])}}} = {tex(value)}")
    return steps


def limit_steps(lim: sp.Limit) -> list[str]:
    f, var, point = lim.args[0], lim.args[1], lim.args[2]
    steps = [tex(lim)]
    direct = f.subs(var, point)
    if direct.has(sp.nan, sp.zoo) or direct is sp.nan:
        steps.append(r"\mathrm{Direct\ substitution\ is\ indeterminate}")
        numerator, denominator = sp.fraction(sp.together(f))
        edge = (0, sp.oo, -sp.oo)
        if denominator != 1 and sp.limit(numerator, var, point) in edge and sp.limit(denominator, var, point) in edge:
            steps.append(
                rf"\mathrm{{L\ Hopital:}}\ \lim_{{{tex(var)} \to {tex(point)}}} \frac{{{tex(sp.diff(numerator, var))}}}{{{tex(sp.diff(denominator, var))}}}"
            )
    else:
        steps.append(rf"\mathrm{{Substitute}}\ {tex(var)} = {tex(point)}:\ {tex(sp.simplify(direct))}")
    return steps


def volume_form(expr: sp.Basic) -> tuple[sp.Basic, sp.Basic, sp.Basic] | None:
    integrals = list(expr.atoms(sp.Integral))
    if len(integrals) != 1 or len(integrals[0].limits) != 1 or len(integrals[0].limits[0]) != 3:
        return None
    integral = integrals[0]
    var, low, high = integral.limits[0]
    if var != X:
        return None
    coefficient, g = integral.function.as_independent(var, as_Add=False)
    if sp.simplify(sp.simplify(expr / integral) * coefficient - sp.pi) != 0:
        return None
    base = g.base if isinstance(g, sp.Pow) and g.exp == 2 else sp.sqrt(g)
    return base, low, high


def calculus(expr: sp.Basic) -> Analysis:
    volume = volume_form(expr)
    if volume:
        return revolve(*volume)
    atoms = sorted(expr.atoms(sp.Derivative, sp.Integral, sp.Limit), key=sp.count_ops)
    steps: list[str] = []
    for atom in atoms:
        if isinstance(atom, sp.Derivative):
            steps += derivative_steps(atom)
        elif isinstance(atom, sp.Integral):
            steps += integral_steps(atom)
        else:
            steps += limit_steps(atom)
    value = sp.simplify(expr.doit())
    if len(atoms) > 1 or expr not in atoms:
        steps.append(rf"{tex(expr)} = {tex(value)}")
    approx = approximation([value])
    if approx:
        steps.append(rf"\approx {approx}")
    plots, points = calculus_plots(atoms, value)
    return make(tex(expr), tex(value), steps, plots, points, [expr, value])


def calculus_plots(atoms: list[sp.Basic], value: sp.Basic) -> tuple[list[PlotSpec], list]:
    if len(atoms) != 1:
        return ([PlotSpec("curve", (value,))] if value.has(X) and univariate(value) else []), []
    atom = atoms[0]
    f = atom.expr if isinstance(atom, sp.Derivative) else atom.function if isinstance(atom, sp.Integral) else atom.args[0]
    if not f.has(X) or not univariate(f):
        return [], []
    plots = [PlotSpec("curve", (f,))]
    points = []
    if isinstance(atom, sp.Integral) and len(atom.limits[0]) == 3:
        plots.append(PlotSpec("area", (f, atom.limits[0][1], atom.limits[0][2])))
    elif value.has(X) and univariate(value):
        plots.append(PlotSpec("curve", (value,)))
    if isinstance(atom, sp.Limit) and atom.args[2].is_finite:
        points.append((atom.args[2], value, 0))
    return plots, points


def revolve(f: sp.Basic, low: sp.Basic, high: sp.Basic) -> Analysis:
    integral = sp.Integral(sp.pi * f**2, (X, low, high))
    value = sp.simplify(integral.doit())
    steps = [
        rf"V = \pi \int_{{{tex(low)}}}^{{{tex(high)}}} \left({tex(f)}\right)^2\,dx",
        rf"V = {tex(integral)}",
    ]
    steps += rule_steps(sp.expand(f**2), X)
    steps.append(rf"V = {tex(value)}")
    approx = approximation([value])
    if approx:
        steps.append(rf"V \approx {approx}")
    source = rf"\mathrm{{revolve}}\ y = {tex(f)},\ {tex(low)} \leq x \leq {tex(high)}"
    plots = [PlotSpec("revolve", (f, low, high)), PlotSpec("curve", (f,))]
    return make(source, rf"V = {tex(value)}", steps, plots, [], [f, low, high])


def substitution_steps(exprs: list[sp.Basic], unknowns: list[sp.Symbol]) -> list[str]:
    try:
        if any(sp.Poly(e, *unknowns).total_degree() > 1 for e in exprs):
            return []
    except Exception:
        return []
    steps, rest = [], list(exprs)
    for var in unknowns:
        chosen = next((e for e in rest if e.has(var)), None)
        if chosen is None:
            continue
        rest.remove(chosen)
        solved = sp.solve(chosen, var)
        if not solved:
            return steps
        steps.append(rf"\mathrm{{From}}\ {tex(chosen)} = 0:\ {tex(var)} = {tex(solved[0])}")
        rest = [sp.expand(e.subs(var, solved[0])) for e in rest]
    return steps


def system(items: list[sp.Basic]) -> Analysis:
    equations = [i if isinstance(i, sp.Equality) else sp.Eq(i, 0, evaluate=False) for i in items]
    exprs = [sp.expand(q.lhs - q.rhs) for q in equations]
    free = set().union(*(e.free_symbols for e in exprs))
    axes = sorted(free & AXES, key=str)
    unknowns = axes or sorted(free, key=str)[: len(exprs)]
    steps = [tex(q) for q in equations] + substitution_steps(exprs, unknowns)
    solutions = sp.solve(exprs, unknowns, dict=True)
    names = ",\\ ".join(tex(v) for v in unknowns)
    listed = [rf"({names}) = ({SEP.join(tex(s.get(v, v)) for v in unknowns)})" for s in solutions]
    result = r";\ ".join(listed) or r"\mathrm{No\ solution}"
    steps += listed
    if Z in free:
        plots = [PlotSpec("implicit3d", (e,)) for e in exprs]
    elif free & AXES:
        plots = [PlotSpec("implicit2d", (e,)) for e in exprs]
    else:
        plots = []
    points = [tuple(s.get(v, 0) for v in (X, Y, Z)) for s in solutions if all(v in s for v in axes)] if axes else []
    source = r";\ ".join(tex(q) for q in equations)
    return make(source, result, steps, plots, points, exprs)


def parametric(items: list[sp.Basic]) -> Analysis:
    coords = [sp.simplify(i) for i in items]
    trig = any(c.has(sp.sin, sp.cos, sp.tan) for c in coords)
    domain = (0.0, float(2 * sp.pi)) if trig else (-3.0, 3.0)
    velocity = [sp.diff(c, T) for c in coords]
    speed = sp.simplify(sp.sqrt(sum(v**2 for v in velocity)))
    vector = r",\ ".join(tex(c) for c in coords)
    steps = [
        rf"\mathbf{{r}}(t) = ({vector})",
        rf"\mathbf{{r}}'(t) = ({SEP.join(tex(v) for v in velocity)})",
        rf"|\mathbf{{r}}'(t)| = {tex(speed)}",
    ]
    if speed.free_symbols <= {T}:
        length = sp.Integral(speed, (T, domain[0], domain[1])).evalf(6)
        steps.append(rf"L_{{[{domain[0]:.3g},\ {domain[1]:.3g}]}} \approx {tex(length)}")
    source = rf"\mathbf{{r}}(t) = ({vector})"
    return make(source, source, steps, [PlotSpec("parametric", tuple(coords), domain)], [], coords, {"t": domain})
