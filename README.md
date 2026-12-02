# AirBoard

Write maths in the air with your finger. AirBoard reads the handwriting from your webcam, solves it with SymPy and plots it in 3D.

## Features

- Air-writing with hand gestures: point to draw, open palm to clear, fist to pause, two-finger swipe to undo
- Handwriting to LaTeX through OpenRouter (offline pix2tex fallback)
- Curves, surfaces, implicit plots, parametric curves, inequalities, areas and solids of revolution
- Step-by-step derivatives, integrals, limits and equation solving
- Parameter sliders for equations like `y = a sin(kx)`
- 3D objects you can grab, scale and rotate with your hands, with live measurements
- Record and replay sessions, export to PNG and PDF

## Setup

Requires Python 3.11 and a webcam.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file next to `app.py`:

```
OPENROUTER_API_KEY=your-key
```

Optional settings: `OPENROUTER_MODEL` (default `google/gemma-3-12b-it`) and `AIRBOARD_BACKEND` (`auto`, `openrouter` or `pix2tex`).

## Run

```
python app.py
```

Draw an equation in the air, then pause for about a second or press Enter to recognise it. You can also type equations in the Edit box.
