import sys
import numpy as np
from PIL import Image
im = np.array(Image.open(sys.argv[1]).convert('L')) > 127
top, bot, left, right = map(int, sys.argv[2:6])
def groups(idx):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= 1: out[-1].append(i)
        else: out.append([i])
    return [((g[0] + g[-1]) / 2, len(g)) for g in out]
# x ticks: ink in a band just inside the bottom frame line.
for depth in (10, 20, 30):
    band = im[bot - 6 - depth: bot - 6, left + 8: right - 8]
    full = np.where(band.all(axis=0))[0] + left + 8
    print('x ticks len>=', depth, groups(full))
for depth in (10, 20, 30):
    band = im[top + 8: bot - 8, left + 6: left + 6 + depth]
    full = np.where(band.all(axis=1))[0] + top + 8
    print('y ticks len>=', depth, groups(full))
