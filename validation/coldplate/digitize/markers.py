# Filled-marker finder: erode away lines and text, label blobs, report bbox centres in data units.
import sys, json
import numpy as np
from PIL import Image
path, x0px, xdx, y0px, ydy = sys.argv[1], *map(float, sys.argv[2:6])  # x = (px - x0px) * xdx ; y = (y0px - py) * ydy
box = list(map(int, sys.argv[6:10]))  # top bot left right (search region)
excl = [list(map(int, e.split(','))) for e in sys.argv[10:]]  # exclusion rects top,bot,left,right
im = np.array(Image.open(path).convert('L')) > 127
t, b, l, r = box
sub = im[t:b, l:r].copy()
for et, eb, el, er in excl:
    sub[max(et - t, 0):max(eb - t, 0), max(el - l, 0):max(er - l, 0)] = False
def erode(a, k):
    out = a.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out &= np.roll(np.roll(a, dy, 0), dx, 1)
    return out
core = erode(sub, 4)  # 9x9 erosion: lines (<= ~6 px) vanish, filled markers (~20 px) survive
# Label connected components of the eroded image (4-connectivity, simple flood fill).
lab = np.zeros(core.shape, np.int32); n = 0; blobs = []
ys, xs = np.nonzero(core)
for y, x in zip(ys, xs):
    if lab[y, x]: continue
    n += 1; stack = [(y, x)]; lab[y, x] = n; pts = []
    while stack:
        cy, cx = stack.pop(); pts.append((cy, cx))
        for ny, nx in ((cy+1,cx),(cy-1,cx),(cy,cx+1),(cy,cx-1)):
            if 0 <= ny < core.shape[0] and 0 <= nx < core.shape[1] and core[ny, nx] and not lab[ny, nx]:
                lab[ny, nx] = n; stack.append((ny, nx))
    p = np.array(pts)
    blobs.append(p)
out = []
for p in blobs:
    # Grow back to the original marker: bounding box of original ink connected around the core.
    cy, cx = p.mean(0)
    y0, y1 = p[:,0].min() - 4, p[:,0].max() + 4
    x0, x1 = p[:,1].min() - 4, p[:,1].max() + 4
    h, w = y1 - y0 + 1, x1 - x0 + 1
    py = (y0 + y1) / 2 + t; pxx = (x0 + x1) / 2 + l
    out.append({"x": (pxx - x0px) * xdx, "y": (y0px - py) * ydy, "w": int(w), "h": int(h), "area": int(len(p))})
out.sort(key=lambda o: (o["x"], -o["y"]))
print(json.dumps(out))
