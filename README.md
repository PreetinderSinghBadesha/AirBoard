# AirBoard

Write maths in the air with your finger. AirBoard reads your handwriting through the webcam, solves it with SymPy, shows the steps and plots the result in 3D.

![Writing y = x² in the air and getting the parabola](docs/screenshots/hero.png)

## Contents

- [Setup](#setup)
- [The screen](#the-screen)
- [Hand gestures](#hand-gestures)
- [Writing equations](#writing-equations)
- [What you can plot and solve](#what-you-can-plot-and-solve)
- [3D objects](#3d-objects)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Record, replay and export](#record-replay-and-export)
- [Tips for good recognition](#tips-for-good-recognition)
- [Teaching with AirBoard](#teaching-with-airboard)

## Setup

You need Python 3.11, a webcam, and an [OpenRouter](https://openrouter.ai) API key for handwriting recognition.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a file called `.env` next to `app.py`:

```
OPENROUTER_API_KEY=your-key
```

Then start the app:

```
python app.py
```

| Setting | Default | What it does |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | none | Key used to read handwriting |
| `OPENROUTER_MODEL` | `google/gemma-3-12b-it` | Vision model used for recognition |
| `AIRBOARD_BACKEND` | `auto` | `auto` uses OpenRouter and falls back to offline pix2tex, `openrouter` uses only OpenRouter, `pix2tex` works fully offline but is less accurate |

## The screen

| Area | What it shows |
| --- | --- |
| Camera panel (left) | Your strokes, the tracked hand skeleton, and a badge with the current gesture |
| 3D view (right) | The plot or your 3D objects. Drag with the mouse to orbit, scroll to zoom, click an object to select it |
| LaTeX | What AirBoard read from your handwriting |
| Edit | The same LaTeX as text. Fix a mistake or type a new equation and press Enter |
| Result | The answer |
| Parameter | A slider for each extra letter in the equation, with Animate to sweep it |
| Steps (bottom right) | The worked solution, step by step |

## Hand gestures

Hold one hand up about 40 to 70 cm from the camera, palm facing it. The badge in the top-left corner of the camera panel always tells you which gesture AirBoard sees.

| Gesture | Name | How to do it | What it does |
| :---: | --- | --- | --- |
| <img src="docs/gestures/draw.png" width="180" alt="Index finger pointing up, drawing a line"> | **Draw** | Point with your index finger, other fingers folded | Writes ink where your fingertip goes |
| <img src="docs/gestures/pause.png" width="180" alt="Closed fist"> | **Pause** | Make a fist | Lifts the pen so you can move to the next symbol. Recognition waits while you hold it |
| <img src="docs/gestures/clear.png" width="180" alt="Open palm held for half a second"> | **Clear** | Show an open palm and hold it for half a second | Wipes the canvas |
| <img src="docs/gestures/undo.png" width="180" alt="Two fingers swiping to the left"> | **Undo** | Raise index and middle finger, swipe quickly to the left | Removes the last stroke |
| <img src="docs/gestures/menu.png" width="180" alt="Three fingers held for half a second"> | **Object menu** | Raise three fingers and hold for half a second | Opens the object menu. Point at a tile, then pinch to add that object. Open palm closes it |
| <img src="docs/gestures/grab.png" width="180" alt="Thumb and index finger pinching an object"> | **Grab** | Pinch thumb and index finger near an object | Picks the object up and moves it. Move your hand closer or further to push it in depth. Release the pinch to drop it |
| <img src="docs/gestures/scale-rotate.png" width="180" alt="Two hands pinching, moving apart and turning"> | **Scale and rotate** | Pinch with both hands on the selected object | Move your hands apart or together to scale. Turn them like a steering wheel to rotate |

When you stop drawing for about 1.2 seconds, AirBoard reads the canvas and solves it. You can also press Enter or click Recognize at any time.

## Writing equations

1. Point your index finger and write the first symbol.
2. Make a fist to lift the pen, move to the next symbol, and point again.
3. Keep writing left to right. Write a small number up and to the right for a power, like the 2 in x².
4. Stop and wait, or press Enter. The LaTeX, the answer, the steps and the plot appear.
5. If something was read wrong, fix it in the Edit box and press Enter, or swipe to undo and write it again.

You can also skip the camera and type straight into the Edit box. Plain forms work, such as `y = sin(x)`, `y = x^2 + 1`, `sqrt(x)`, `π` and `f(x) = x^2 - 4`, as well as LaTeX like `\frac{d}{dx} \sin(x^2)`.

## What you can plot and solve

### Curves and parameters

`y = a sin(k x)` gives you a slider for `a` and `k`. Drag it to see the graph change, or press Animate to sweep it.

![Sine wave with sliders for a and k](docs/screenshots/parameters.png)

### Surfaces

Anything of the form `z = f(x, y)` becomes a surface. AirBoard finds and marks the maxima, minima and saddle points.

![The surface z = sin(x) cos(y) with critical points marked](docs/screenshots/surface.png)

### Calculus with steps

Integrals, derivatives and limits are worked out step by step. A definite integral also shades the area under the curve.

![The integral of sin(x) from 0 to pi, solved in steps](docs/screenshots/calculus.png)

### Everything it understands

| Type | Examples |
| --- | --- |
| Curve | `y = x^2 - 4`, `y = e^x`, `y = \ln(x)`, `f(x) = \sin(x)/x` |
| Surface | `z = x^2 - y^2`, `z = \sin(x)\cos(y)` |
| Implicit 2D | `x^2 + y^2 = 9`, `x^2/9 + y^2/4 = 1` |
| Implicit 3D | `x^2 + y^2 + z^2 = 4`, `x^2 + y^2 - z^2 = 1` |
| Parametric | `(\cos t, \sin t, t/4)` |
| Equation | `x^2 - 5x + 6 = 0` |
| System | `x + y = 5, x - y = 1` |
| Inequality | `x^2 > 4` (one variable) |
| Derivative | `\frac{d}{dx} \sin(x^2)` |
| Integral | `\int x e^x dx`, `\int_0^{\pi} \sin(x) dx` |
| Limit | `\lim_{x \to 0} \sin(x)/x` |
| Solid of revolution | `revolve y = \sqrt{x}, 0, 4` |
| Expression | `\frac{x^2 - 1}{x - 1}` (simplified) |

## 3D objects

Add an object from the **Add object** menu, with keys **1** to **9**, or with the three-finger menu gesture:

![The three-finger object menu with cone highlighted](docs/screenshots/menu.png)

| Key | Object | Size letters |
| :---: | --- | --- |
| 1 | Sphere | `r` |
| 2 | Cube | `a` |
| 3 | Cylinder | `r`, `h` |
| 4 | Cone | `r`, `h` |
| 5 | Circle | `r` |
| 6 | Plane | `s` |
| 7 | Vector | `l` |
| 8 | Point | none |
| 9 | Line | `l` |

Pinch to grab an object, or use both hands to scale and rotate it. The panel under the 3D view shows the live volume, surface area, size, centroid, and distance to every other object.

![Two hands scaling the selected sphere, with its measurements](docs/screenshots/objects.png)

To set an exact size, select the object and write or type an equation like `r = 3` or `h = 5`.

## Keyboard shortcuts

| Key | Action |
| --- | --- |
| Enter | Recognize the canvas now |
| C | Clear canvas |
| Ctrl+Z | Undo last stroke |
| 1 to 9 | Add an object |
| Delete | Delete the selected object |
| G / A / L | Toggle grid, axes and labels |
| T | Toggle dark theme |
| R | Reset the 3D view |
| Ctrl+R | Start or stop recording |
| Ctrl+O | Replay a recording |
| Ctrl+P | Export the 3D view as PNG |
| Ctrl+E | Export the session as PDF |
| Esc | Close the object menu |

## Record, replay and export

- **Record** (Ctrl+R) saves every stroke, equation and object move to a `.airboard.json` file.
- **Replay** (Ctrl+O) plays a recording back at its original speed. It's useful for preparing a lesson in advance.
- **Export PNG** saves the current 3D view.
- **Export PDF** writes every equation from the session, with its result and steps, as handout pages.

## Tips for good recognition

- Use a plain background behind your hand and good, even light.
- Write large. Each symbol should be about a hand's height on screen.
- Make a fist between symbols so they don't join into one stroke.
- Write powers small and clearly raised, or write a `^` before them.
- If recognition is wrong, edit the text. That's faster than writing again.

## Teaching with AirBoard

- **Explaining a graph:** write `y = a x^2 + b`, then drag the sliders so students see how each letter changes the shape.
- **Calculus:** write an integral and step through the solution panel line by line, then show the shaded area.
- **Geometry:** add a sphere and a cylinder, change `r = 2` and `h = 4`, and compare the volumes in the measurements panel.
- **Lesson prep:** record the lesson beforehand, replay it in class, and hand out the PDF export afterwards.
