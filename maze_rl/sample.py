"""Random maze generator."""
import random

import cv2
import numpy as np


def carve(cols, rows, seed=0, loops=0.0):
    """Depth-first maze, (2*rows+1, 2*cols+1) array, True = wall."""
    rng = random.Random(seed)
    grid = np.ones((2 * rows + 1, 2 * cols + 1), bool)
    stack, seen = [(0, 0)], {(0, 0)}
    grid[1, 1] = False
    while stack:
        x, y = stack[-1]
        options = [(dx, dy) for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0))
                   if 0 <= x + dx < cols and 0 <= y + dy < rows and (x + dx, y + dy) not in seen]
        if not options:
            stack.pop()
            continue
        dx, dy = rng.choice(options)
        grid[2 * y + 1 + dy, 2 * x + 1 + dx] = False
        x, y = x + dx, y + dy
        grid[2 * y + 1, 2 * x + 1] = False
        seen.add((x, y))
        stack.append((x, y))
    for y in range(1, 2 * rows):  # remove a few walls to create loops
        for x in range(1, 2 * cols):
            if (x + y) % 2 and grid[y, x] and rng.random() < loops:
                grid[y, x] = False
    return grid


def draw(grid, corridor=20, wall=4, margin=20, openings=True):
    grid = grid.copy()
    if openings:
        grid[0, 1] = grid[-1, -2] = False
    img = np.where(grid, 0, 255).astype(np.uint8)
    for axis in (0, 1):
        sizes = [corridor if i % 2 else wall for i in range(img.shape[axis])]
        img = np.repeat(img, sizes, axis=axis)
    return cv2.cvtColor(np.pad(img, margin, constant_values=255), cv2.COLOR_GRAY2BGR)


def encode(img, ext=".png") -> bytes:
    return cv2.imencode(ext, img)[1].tobytes()
