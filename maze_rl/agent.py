"""Tabular Q-learning with prioritised sweeping (Dyna-Q)."""
import heapq
import random
from dataclasses import dataclass, field

STEP, BUMP = -1.0, -2.0


@dataclass
class Result:
    episodes: list = field(default_factory=list)
    escape: list = field(default_factory=list)  # greedy run after training
    converged: bool = False


class Environment:
    def __init__(self, neighbours, start, goal):
        self._neighbours, self.start, self._goal = neighbours, start, goal
        self.size = len(neighbours)

    def step(self, state, action):
        nxt = self._neighbours[state][action]
        if nxt < 0:
            return state, BUMP, False
        return nxt, STEP, nxt == self._goal


class Agent:
    def __init__(self, n_states, planning=3, epsilon=0.1, seed=0):
        # rewards are negative, so starting at 0 pushes the agent to try new moves
        self.q = [[0.0] * 4 for _ in range(n_states)]
        self.model = {}  # (state, action) -> (next, reward, done)
        self.sources = [set() for _ in range(n_states)]  # predecessors
        self.queue = []
        self.planning, self.epsilon = planning, epsilon
        self.rng = random.Random(seed)

    def act(self, state, explore=True):
        if explore and self.rng.random() < self.epsilon:
            return self.rng.randrange(4)
        q = self.q[state]
        best = max(q)
        return self.rng.choice([a for a in range(4) if q[a] == best])

    def error(self, state, action):
        nxt, reward, done = self.model[state, action]
        return reward + (0.0 if done else max(self.q[nxt])) - self.q[state][action]

    def learn(self, state, action, nxt, reward, done):
        self.model[state, action] = (nxt, reward, done)
        self.sources[nxt].add((state, action))
        self._update(state, action)
        for _ in range(self.planning):
            if not self.queue:
                break
            _, s, a = heapq.heappop(self.queue)
            self._update(s, a)

    def _update(self, state, action):
        # deterministic maze, so alpha = 1 and gamma = 1
        before = max(self.q[state])
        self.q[state][action] += self.error(state, action)
        if self.planning and max(self.q[state]) != before:
            for s, a in self.sources[state]:
                err = abs(self.error(s, a))
                if err > 1e-9:
                    heapq.heappush(self.queue, (-err, s, a))


def train(env, max_episodes=500, planning=3, epsilon=0.1, seed=0) -> Result:
    agent, result = Agent(env.size, planning, epsilon, seed), Result()
    for episode in range(max_episodes):
        agent.epsilon = epsilon * 0.9 ** episode
        state, done, path = env.start, False, [env.start]
        while not done:
            action = agent.act(state)
            nxt, reward, done = env.step(state, action)
            agent.learn(state, action, nxt, reward, done)
            state = nxt
            path.append(state)
        result.episodes.append(path)
        result.escape, result.converged = _exam(env, agent)
        if result.converged:
            break
    if not result.converged:
        result.escape = min(result.episodes, key=len)
    return result


def _exam(env, agent):
    """Greedy run. Q never goes below the true value, so if the run reaches the
    exit with no TD error left on the path, the path is a shortest one."""
    state, path = env.start, [env.start]
    for _ in range(env.size):
        action = agent.act(state, explore=False)
        if (state, action) not in agent.model or abs(agent.error(state, action)) > 1e-9:
            return path, False
        state, _, done = env.step(state, action)
        path.append(state)
        if done:
            return path, True
    return path, False
