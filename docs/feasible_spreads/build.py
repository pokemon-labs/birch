# Builds feasible_spreads.html from source.html: computes the figure's
# polygons and fills in the points=CUT, FEAS, LO and HI placeholders.
#
#   python3 docs/feasible_spreads/build.py
import pathlib

import numpy as np

# The (HP, Def) face: a base-100 HP and Def foe with IV 31, a run that fixes
# H * D to +-4%, and C = 70 points left after the offence.
H0, D0, c = 341, 236, 97526
clo, chi = c * 0.96, c * 1.04
C = 70
X0, Y0, S = 48, 16, 5.2  # SVG origin, px per point


def px(h):
    return X0 + h * S


def py(d):
    return Y0 + (63 - d) * S


def lo(h):
    return clo / (H0 + h) - D0


def hi(h):
    return chi / (H0 + h) - D0


hs = np.linspace(0, 63, 400)


def poly(top, bot):
    pts = [(h, top(h), bot(h)) for h in hs if top(h) >= bot(h)]
    up = " ".join(f"{px(h):.1f},{py(t):.1f}" for h, t, b in pts)
    dn = " ".join(f"{px(h):.1f},{py(b):.1f}" for h, t, b in reversed(pts))
    return up + " " + dn


def curve(f):
    return " ".join(f"{px(h):.1f},{py(f(h)):.1f}" for h in hs if 0 <= f(h) <= 63)


points = {
    "CUT": poly(lambda h: min(63, hi(h)), lambda h: max(0, lo(h), C - h)),
    "FEAS": poly(lambda h: min(63, hi(h), C - h), lambda h: max(0, lo(h))),
    "LO": curve(lo),
    "HI": curve(hi),
}

here = pathlib.Path(__file__).parent
html = (here / "source.html").read_text()
for k, v in points.items():
    html = html.replace(f"points={k}", f'points="{v}"')
assert "points=CUT" not in html
(here / "feasible_spreads.html").write_text(html)
print("wrote", here / "feasible_spreads.html")
