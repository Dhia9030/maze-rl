"""Convert a maze image to a graph (nodes in corridors, edges that cross no wall)."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

MIN_SIDE, MAX_SIDE = 500, 2000


class MazeError(ValueError):
    pass


@dataclass
class Maze:
    image: np.ndarray  # BGR
    scale: float  # resize factor
    nodes: np.ndarray  # (N, 2) x, y in pixels
    neighbours: list  # [node][up, right, down, left], -1 = wall
    start: int
    goal: int
    corridor: float  # width in pixels
    endpoints: str  # how start and goal were found


def decode_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if img is None:
        raise MazeError("That file is not an image I can read (try PNG or JPG).")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # transparent background to white
        alpha = img[:, :, 3:] / 255.0
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return img


def read_maze(data: bytes, start=None, goal=None, swap=False) -> Maze:
    """start and goal are optional (x, y) pixels in the original image."""
    img = decode_image(data)
    side = max(img.shape[:2])
    scale = 1.0
    if side < MIN_SIDE:
        scale = float(-(-MIN_SIDE // side))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    elif side > MAX_SIDE:
        scale = MAX_SIDE / side
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    height, width = img.shape[:2]
    given = [None if p is None else (min(max(p[0] * scale, 0), width - 1), min(max(p[1] * scale, 0), height - 1))
             for p in (start, goal)]
    maze = _build(img, scale, given)
    if swap:
        maze.start, maze.goal = maze.goal, maze.start
    return maze


def _build(img, scale, given):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if int(gray.max()) - int(gray.min()) < 30:
        raise MazeError("The picture has no clear contrast between walls and paths.")
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    wall = gray <= threshold
    if _light_walls(wall):
        wall = ~wall
    markers, coloured = _find_markers(img)
    if markers:
        wall &= ~coloured
    wall, hull = _clean(wall)
    free = ~wall & hull

    distance, width = _thickness(free)
    if width < 2:
        raise MazeError("I could not find any corridors in this picture.")
    width = max(3.0, width)

    points, how = _endpoints(free, hull, width, markers, given)
    for xs, ys in _lattices(distance, hull, width):
        nodes, neighbours = _graph(free, distance, xs, ys)
        if len(nodes) < 2:
            continue
        s, g = (_nearest(nodes, free, p) for p in points)
        if s != g and shortest_path(neighbours, s, g):
            return Maze(img, scale, nodes, neighbours, s, g, width, how)
    raise MazeError(
        f"I found no open route between the start and the exit (located by: {how}). "
        "Pick the start and the exit by hand, or use a sharper picture.")


def _thickness(mask):
    """Distance transform and median width of the mask."""
    distance = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3)))) & mask
    return distance, 2 * float(np.median(distance[ridge])) - 1 if ridge.any() else 0.0


def _light_walls(dark):
    """True if the maze is drawn with thin light lines on a dark background."""
    border = np.concatenate([dark[0], dark[-1], dark[:, 0], dark[:, -1]])
    return border.mean() > 0.5 and _thickness(~dark)[1] < 0.6 * _thickness(dark)[1]


def _find_markers(img):
    """Green blob = start, red blob = exit."""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    vivid = (s > 110) & (v > 90)
    masks = (vivid & (h > 38) & (h < 88), vivid & ((h < 9) | (h > 171)))
    points = []
    for mask in masks:
        count, _, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if count < 2:
            return None, None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        _, _, w, hh, area = stats[i]
        compact = area > 0.4 * w * hh and max(w, hh) < 0.25 * max(img.shape[:2])
        if not compact or area < 0.6 * mask.sum() or area < 9:
            return None, None
        points.append(tuple(centres[i]))
    # include the antialiased border
    grown = cv2.dilate((masks[0] | masks[1]).astype(np.uint8), np.ones((5, 5))) > 0
    return points, grown & (s > 50)


def _clean(wall):
    """Remove small specks and everything outside the maze."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wall.astype(np.uint8), connectivity=8)
    if count < 2:
        raise MazeError("I could not find any walls in this picture.")
    extent = stats[:, 2:4].max(axis=1)
    keep = stats[:, cv2.CC_STAT_AREA] >= 6
    keep[0] = False
    if not keep.any():
        raise MazeError("I could not find any walls in this picture.")
    main = keep & (extent >= 0.25 * extent[1:].max())
    ys, xs = np.nonzero(main[labels])
    outline = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    hull = cv2.fillConvexPoly(np.zeros(wall.shape, np.uint8), outline, 1) > 0
    return keep[labels], hull


def _endpoints(free, hull, width, markers, given):
    if all(given):
        return given, "your choice"
    if markers:
        found, how = markers, "green and red markers"
    else:
        # gaps in the outer wall
        inner = cv2.erode(np.pad(hull, 1).astype(np.uint8), np.ones((3, 3)))[1:-1, 1:-1] > 0
        ring = (free & ~inner).astype(np.uint8)
        count, _, stats, centres = cv2.connectedComponentsWithStats(ring, connectivity=8)
        gaps = [tuple(centres[i]) for i in range(1, count) if stats[i, 2:4].max() >= 0.4 * width]
        ys, xs = np.nonzero(hull)
        if len(gaps) >= 2:
            pairs = [(np.hypot(a[0] - b[0], a[1] - b[1]), a, b)
                     for i, a in enumerate(gaps) for b in gaps[i + 1:]]
            _, a, b = max(pairs)
            found, how = sorted((a, b), key=lambda p: (p[1], p[0])), "openings in the outer wall"
        elif gaps:
            found, how = [(xs.mean(), ys.mean()), gaps[0]], "centre to the only opening"
        else:
            found, how = [(xs.min(), ys.min()), (xs.max(), ys.max())], "opposite corners (no opening found)"
    if any(given):
        how = "your choice and " + how
    return [g or f for g, f in zip(given, found)], how


def _lattices(distance, hull, width):
    """Candidate grids: one node per cell first, then finer grids for
    circular or irregular mazes."""
    ys, xs = np.nonzero(hull)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    def centres(lo, hi, n):
        wall = max(0.0, (hi - lo - n * width) / (n + 1))
        edge = wall + width / 2
        return np.linspace(lo + edge, hi - edge, n).astype(int)

    size_x, size_y = x1 - x0, y1 - y0
    fits = []
    for nx in range(max(2, int(size_x / (2.4 * width))), int(size_x / (0.9 * width)) + 2):
        guess = round(nx * size_y / size_x)
        for ny in range(max(2, guess - 1), guess + 2):
            cx, cy = centres(x0, x1, nx), centres(y0, y1, ny)
            d = distance[np.ix_(cy, cx)]
            d = d[d > 1]
            if d.size:
                fits.append((float(np.minimum(d / (width / 2), 1).mean()), nx * ny, cx, cy))
    if fits:
        best = max(f[0] for f in fits)
        if best > 0.8:
            _, _, cx, cy = max((f for f in fits if f[0] >= 0.95 * best), key=lambda f: f[1])
            yield cx, cy
    for fraction in (0.6, 0.4, 0.25):
        step = max(2, int(width * fraction))
        yield np.arange(x0 + step // 2, x1, step), np.arange(y0 + step // 2, y1, step)


def _graph(free, distance, xs, ys):
    ok = distance[np.ix_(ys, xs)] > 1
    ids = np.where(ok, np.cumsum(ok).reshape(ok.shape) - 1, -1)
    blocked = (~free).astype(np.int32)
    along_x, along_y = blocked[ys].cumsum(axis=1), blocked[:, xs].cumsum(axis=0)
    links = np.full((*ok.shape, 4), -1)
    # an edge is open if there is no wall pixel between its two nodes
    right = ok[:, 1:] & ok[:, :-1] & (along_x[:, xs[1:]] == along_x[:, xs[:-1]])
    down = ok[1:] & ok[:-1] & (along_y[ys[1:]] == along_y[ys[:-1]])
    links[:, :-1, 1] = np.where(right, ids[:, 1:], -1)
    links[:, 1:, 3] = np.where(right, ids[:, :-1], -1)
    links[:-1, :, 2] = np.where(down, ids[1:], -1)
    links[1:, :, 0] = np.where(down, ids[:-1], -1)
    row, col = np.nonzero(ok)
    return np.column_stack([xs[col], ys[row]]), links[ok].tolist()


def _nearest(nodes, free, point):
    """Closest node with a clear line to the point, else the closest one."""
    gaps = np.hypot(nodes[:, 0] - point[0], nodes[:, 1] - point[1])
    order = np.argsort(gaps)
    for i in order[:12]:
        n = int(gaps[i]) + 2
        line = np.linspace(point, nodes[i], n).astype(int)
        line = line[min(3, n - 1):]  # the point can be on a wall edge
        if free[line[:, 1], line[:, 0]].all():
            return int(i)
    return int(order[0])


def shortest_path(neighbours, start, goal):
    """BFS, only used to check the maze and compare with the agent."""
    parent, queue = {start: None}, deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for nxt in neighbours[node]:
            if nxt >= 0 and nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    return None
