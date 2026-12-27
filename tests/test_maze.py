import cv2
import numpy as np
import pytest

from maze_rl.agent import Environment, train
from maze_rl.replay import page, solve, write_video
from maze_rl.sample import carve, draw, encode
from maze_rl.vision import MazeError, read_maze


def check(data, **kw):
    r = solve(data, **kw)
    assert r["converged"]
    assert len(r["runs"][-1]["path"]) - 1 == r["shortest"]
    return r


@pytest.mark.parametrize("corridor,wall", [(20, 2), (20, 6), (16, 16), (30, 1), (9, 3)])
@pytest.mark.parametrize("cols,rows", [(8, 8), (20, 12)])
def test_wall_styles(corridor, wall, cols, rows):
    r = check(encode(draw(carve(cols, rows, 1), corridor, wall)))
    assert r["endpoints"] == "openings in the outer wall"


def test_one_node_per_cell():
    m = read_maze(encode(draw(carve(15, 10, 3), 20, 4)))
    assert len(m.nodes) == 150


def test_jpeg_with_loops():
    check(encode(draw(carve(15, 15, 2, loops=0.1), 22, 4), ".jpg"))


def test_one_pixel_per_tile():
    check(encode(draw(carve(12, 12, 4), 1, 1, margin=0)))


def test_light_walls_on_dark():
    r = check(encode(255 - draw(carve(12, 12, 5))))
    assert r["endpoints"] == "openings in the outer wall"


def test_light_walls_without_openings():
    m = read_maze(encode(255 - draw(carve(12, 12, 5), openings=False)))
    assert len(m.nodes) == 144


def test_rotated():
    img = draw(carve(8, 8, 6), 40, 6, margin=120)
    h, w = img.shape[:2]
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 7, 1), (w, h), borderValue=(255,) * 3)
    check(encode(img))


def test_colour_markers():
    img = draw(carve(10, 10, 7), openings=False)
    a, b = 20 + 4 + 10 + 24 * 5, 20 + 4 + 10
    cv2.circle(img, (a, a), 7, (0, 180, 0), -1, cv2.LINE_AA)
    cv2.circle(img, (b, a), 7, (0, 0, 220), -1, cv2.LINE_AA)
    r = check(encode(img))
    assert r["endpoints"] == "green and red markers"
    assert np.hypot(*(np.array(r["nodes"][r["start"]]) / r["scale"] - (a, a))) < 5


def test_circular():
    img = np.full((700, 700, 3), 255, np.uint8)
    for i, gap in enumerate((90, 270, 90, 270)):
        radius = 300 - 65 * i
        half = np.degrees(25 / radius)
        cv2.ellipse(img, (350, 350), (radius, radius), 0, gap + half, gap + 360 - half, (0, 0, 0), 5)
    r = check(encode(img))
    assert r["endpoints"] == "centre to the only opening"


def test_chosen_points():
    r = check(encode(draw(carve(10, 10, 8))), start=(34, 34), goal=(34 + 24 * 4, 34 + 24 * 7))
    assert r["endpoints"] == "your choice"


def test_moves_never_cross_walls():
    m = read_maze(encode(draw(carve(12, 9, 9), 18, 2)))
    gray = cv2.cvtColor(m.image, cv2.COLOR_BGR2GRAY)
    for a, links in enumerate(m.neighbours):
        for b in links:
            if b >= 0:
                (x0, x1), (y0, y1) = (sorted(v) for v in zip(m.nodes[a], m.nodes[b]))
                assert gray[y0:y1 + 1, x0:x1 + 1].min() == 255


@pytest.mark.parametrize("data", [b"", b"nope", encode(np.full((50, 50, 3), 255, np.uint8))])
def test_bad_pictures(data):
    with pytest.raises(MazeError):
        read_maze(data)


def test_sealed_exit():
    grid = carve(8, 8, 1)
    grid[-3, -3:] = grid[-3:, -3] = True
    with pytest.raises(MazeError):
        read_maze(encode(draw(grid)))


def test_plain_q_learning_also_learns():
    m = read_maze(encode(draw(carve(6, 6, 1))))
    r = train(Environment(m.neighbours, m.start, m.goal), planning=0, max_episodes=3000)
    assert r.converged


def test_outputs(tmp_path):
    r = solve(encode(draw(carve(5, 5, 1))))
    assert "/*REPLAY*/null" not in page(r)
    write_video(r, tmp_path / "v.mp4")
    video = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) > 60
    video.release()
