"""Solve a maze image and export the runs as HTML or MP4."""
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .agent import Environment, train
from .vision import read_maze, shortest_path

PLAYER = Path(__file__).with_name("player.html")
FPS = 30


def solve(data: bytes, start=None, goal=None, swap=False, planning=None, seed=0) -> dict:
    maze = read_maze(data, start, goal, swap)
    if planning is None:
        planning = max(3, len(maze.nodes) // 200)
    result = train(Environment(maze.neighbours, maze.start, maze.goal), planning=planning, seed=seed)
    total = len(result.episodes)
    # keep a few episodes, mostly early ones
    picks = sorted({0, total - 1} | {round((total - 1) * f ** 2) for f in (0.2, 0.4, 0.6, 0.8)})
    runs = [{"name": f"Attempt {i + 1}", "path": result.episodes[i], "final": False} for i in picks]
    runs.append({"name": "Escape", "path": result.escape, "final": True})
    for run in runs:
        steps = len(run["path"]) - 1
        run["seconds"] = round(min(9.0, 2.0 + math.log10(steps + 1) * 1.6 + (1.5 if run["final"] else 0)), 2)
    _, png = cv2.imencode(".png", maze.image)
    return {
        "image": "data:image/png;base64," + base64.b64encode(png).decode(),
        "width": maze.image.shape[1], "height": maze.image.shape[0], "scale": maze.scale,
        "corridor": maze.corridor, "nodes": maze.nodes.tolist(),
        "start": maze.start, "goal": maze.goal, "endpoints": maze.endpoints,
        "attempts": total, "converged": result.converged,
        "shortest": len(shortest_path(maze.neighbours, maze.start, maze.goal)) - 1,
        "runs": runs,
    }


def page(replay=None) -> str:
    data = json.dumps(replay, separators=(",", ":")).replace("<", "\\u003c")
    return PLAYER.read_text(encoding="utf-8").replace("/*REPLAY*/null", data)


def write_video(replay: dict, path, max_side=900):
    import imageio.v2 as imageio

    raw = np.frombuffer(base64.b64decode(replay["image"].split(",")[1]), np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    k = min(1.0, max_side / max(image.shape[:2]))
    h, w = (max(2, int(side * k) // 2 * 2) for side in image.shape[:2])  # h264 needs even sizes
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    points = (np.array(replay["nodes"]) * k).round().astype(int).tolist()
    size = max(3, int(replay["corridor"] * k * 0.36))
    line = max(2, size // 2)
    bar = 44

    with imageio.get_writer(str(path), fps=FPS, codec="libx264", quality=8, macro_block_size=2) as out:
        for run in replay["runs"]:
            nodes, last = run["path"], len(run["path"]) - 1
            colour = (92, 160, 22) if run["final"] else (30, 120, 245)  # BGR
            trail, mask, drawn = np.full_like(image, colour), np.zeros((h, w), np.uint8), 0
            moving = int(run["seconds"] * FPS)
            for f in range(moving + FPS // 2):
                at = min(1.0, f / (moving - 1)) * last
                i = int(at)
                while drawn < i:
                    cv2.line(mask, points[nodes[drawn]], points[nodes[drawn + 1]], 255, line)
                    drawn += 1
                a, b = points[nodes[i]], points[nodes[min(i + 1, last)]]
                here = (round(a[0] + (b[0] - a[0]) * (at - i)), round(a[1] + (b[1] - a[1]) * (at - i)))
                frame = image.copy()
                blend = cv2.addWeighted(frame, 0.35, trail, 0.65, 0)
                frame[mask > 0] = blend[mask > 0]
                cv2.circle(frame, points[replay["start"]], size, (108, 160, 18), 2, cv2.LINE_AA)
                cv2.circle(frame, points[replay["goal"]], size, (60, 60, 220), 2, cv2.LINE_AA)
                cv2.circle(frame, here, size, (150, 60, 40), -1, cv2.LINE_AA)
                for side in (-1, 1):
                    eye = (here[0] + side * max(1, size * 2 // 5), here[1] - size // 5)
                    cv2.circle(frame, eye, max(1, size // 4), (255, 255, 255), -1, cv2.LINE_AA)
                canvas = np.full((h + bar, w, 3), 32, np.uint8)
                canvas[bar:] = frame
                cv2.putText(canvas, f"{run['name']}   step {i} / {last}", (12, 29),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
                out.append_data(canvas[:, :, ::-1])
