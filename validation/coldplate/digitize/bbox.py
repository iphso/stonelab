# For each marker core (from markers.py output on stdin), the full marker's bounding box from the
# original ink: rows/cols within a +-14 px window whose ink run through the core column/row is solid.
import sys, json
import numpy as np
from PIL import Image
path, x0px, xdx, y0px, ydy = sys.argv[1], *map(float, sys.argv[2:6])
im = np.array(Image.open(path).convert('L')) > 127
for o in json.load(sys.stdin):
    cx = o["x"] / xdx + x0px; cy = y0px - o["y"] / ydy
    cx, cy = int(round(cx)), int(round(cy))
    # Vertical extent through the centre column, horizontal through the centre row.
    col = im[cy - 16: cy + 17, cx]; row = im[cy, cx - 16: cx + 17]
    def span(a):
        c = 16; lo = c; hi = c
        while lo > 0 and a[lo - 1]: lo -= 1
        while hi < len(a) - 1 and a[hi + 1]: hi += 1
        return lo - 16, hi - 16
    (vlo, vhi), (hlo, hhi) = span(col), span(row)
    yb = cy + (vlo + vhi) / 2
    print(f'x {o["x"]*1000:7.3f} mm  core {o["y"]:6.2f}  bbox-centre {(y0px - yb) * ydy:6.2f} C  height {vhi - vlo + 1} px width {hhi - hlo + 1} px')
