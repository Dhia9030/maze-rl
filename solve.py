"""Command line: python solve.py maze.png [--start x,y --goal x,y]"""
import argparse
import sys
import webbrowser
from pathlib import Path

from maze_rl.replay import page, solve, write_video
from maze_rl.vision import MazeError


def point(text):
    x, y = text.split(",")
    return float(x), float(y)


def main():
    p = argparse.ArgumentParser(description="Teach an agent to escape the maze in a picture.")
    p.add_argument("image", type=Path)
    p.add_argument("--start", type=point, help="x,y in picture pixels (default: detected)")
    p.add_argument("--goal", type=point, help="x,y in picture pixels (default: detected)")
    p.add_argument("--swap", action="store_true", help="swap the start and the exit")
    p.add_argument("--planning", type=int, help="memories replayed per step (default: by maze size; 0 = plain Q-learning)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--no-video", action="store_true", help="skip the MP4")
    p.add_argument("--open", action="store_true", help="open the interactive page when done")
    a = p.parse_args()
    try:
        replay = solve(a.image.read_bytes(), a.start, a.goal, a.swap, a.planning, a.seed)
    except (OSError, MazeError) as e:
        sys.exit(f"Error: {e}")
    print(f"Start and exit found by: {replay['endpoints']}")
    print(f"First attempt: {len(replay['runs'][0]['path']) - 1} steps")
    print(f"After {replay['attempts']} attempts: {len(replay['runs'][-1]['path']) - 1} steps "
          f"(shortest possible: {replay['shortest']})")
    a.out.mkdir(parents=True, exist_ok=True)
    html = a.out / f"{a.image.stem}.html"
    html.write_text(page(replay), encoding="utf-8")
    print(f"Interactive replay: {html}")
    if not a.no_video:
        video = a.out / f"{a.image.stem}.mp4"
        write_video(replay, video)
        print(f"Video: {video}")
    if a.open:
        webbrowser.open(html.resolve().as_uri())


if __name__ == "__main__":
    main()
