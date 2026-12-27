# maze-rl

An agent learns to escape a 2D maze given as an image. The runs can be watched
in the browser or exported as MP4.

![How it learns](docs/how_it_learns.png)

## Method

- **State:** position in the maze
- **Actions:** up, right, down, left
- **Reward:** -1 per step, -2 for hitting a wall
- **Update:** Q(s, a) = r + max Q(s', .), alpha = gamma = 1 because the maze is deterministic
- **Exploration:** Q starts at 0 (optimistic) and epsilon = 0.1 x 0.9^(episode - 1)
- **Planning:** past transitions are replayed, largest error first (Dyna-Q with prioritised sweeping)

The image is converted to a graph with OpenCV. The agent does not see the graph,
it only gets the result of its own moves. Every step of a 3x3 example is drawn
in `docs/3x3_attempt_1.png` to `docs/3x3_attempt_3.png`.

## Results

| Maze | First episode | After training | Shortest path (BFS) | Episodes |
|---|---|---|---|---|
| `examples/maze.png` | 2067 steps | 98 | 98 | 49 |
| `examples/circular.png` | 2037 steps | 68 | 68 | 55 |

## Run

```
pip install -r requirements.txt
python app.py
python solve.py examples/maze.png --open
python solve.py examples/maze.png --planning 0
pytest
```

`--planning 0` is plain Q-learning. Start and exit are detected from the gaps in
the outer wall or from a green and a red dot, or set with `--start` and `--goal`.

## Limits

- The agent is trained from scratch on each maze
- Tested on drawn mazes, not on photos
