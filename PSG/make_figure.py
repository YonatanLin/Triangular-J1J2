"""
    TikZ picture of the nematic NNN hopping in the gauge of MonopoleCondensatePiFluxModel (PSG/nematic_psg.py), written
    to PSG/figure_pattern.tex: NN bonds thick (t < 0) or thin (t > 0), NNN bonds from two sites red (+c) / blue (-c),
    the forbidden e2 - 2 e1 bonds dotted gray. Run from Code/: python PSG/make_figure.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NX, NY = 5, 3


def nn_sign(x):
    return 1 - 2 * ((x + 1) % 2)


def pos(x, y):
    return x + 0.5 * y, np.sqrt(3) / 2 * y


NNN_PATTERN = {(1, 1): lambda x: (-1) ** x, (-1, 2): lambda x: -1, (-2, 1): lambda x: 0}

lines = [r"\begin{tikzpicture}[scale=1.25]"]
for x in range(NX):
    for y in range(NY):
        for dr, amp in (((1, 0), 1), ((0, 1), nn_sign(x)), ((-1, 1), -nn_sign(x))):
            xj, yj = x + dr[0], y + dr[1]
            if 0 <= xj < NX and 0 <= yj < NY:
                (x0, y0), (x1, y1) = pos(x, y), pos(xj, yj)
                w = "line width=1.8pt" if amp < 0 else "line width=0.5pt"
                lines.append(rf"\draw[{w}] ({x0:.3f},{y0:.3f}) -- ({x1:.3f},{y1:.3f});")
for x0, y0 in ((2, 0), (3, 0)):
    for dr, f in NNN_PATTERN.items():
        xj, yj = x0 + dr[0], y0 + dr[1]
        (a0, b0), (a1, b1) = pos(x0, y0), pos(xj, yj)
        amp = f(x0)
        style = "red, line width=1.1pt, -{Stealth[length=5pt]}" if amp > 0 else \
            ("blue, line width=1.1pt, -{Stealth[length=5pt]}" if amp < 0 else "gray, dotted, line width=1.1pt")
        lines.append(rf"\draw[{style}] ({a0:.3f},{b0:.3f}) -- ({a1:.3f},{b1:.3f});")
for x in range(NX):
    for y in range(NY):
        px, py = pos(x, y)
        lines.append(rf"\fill ({px:.3f},{py:.3f}) circle (1.6pt);")
for x in range(NX):
    px, py = pos(x, 0)
    lines.append(rf"\node[below] at ({px:.3f},{py - 0.05:.3f}) {{\scriptsize $x={x}$}};")
lines.append(r"\draw[-{Stealth}] (-0.6,-0.55) -- (0.4,-0.55) node[right] {\scriptsize $e_1$};")
lines.append(r"\draw[-{Stealth}] (-0.6,-0.55) -- (-0.1,0.316) node[above] {\scriptsize $e_2$};")
lines.append(r"\end{tikzpicture}")
with open(os.path.join(HERE, "figure_pattern.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
