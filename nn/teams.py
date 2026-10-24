"""Exp3 over the team pool (draft, 2026-10-23): the team-building half of
Ataraxos, amortized into a fixed pool (the user's, 2026-10-23). The setup
network becomes one weight per team.

Both sides of every self-play game draw from one distribution p, mixed with
uniform exploration: p = (1 - gamma) softmax(log_w) + gamma / K. A game is
two Exp3 rounds, one per side: P1's team gets s = (result + 1) / 2 (a tie is
1/2), P2's 1 - s, each as the importance-weighted estimate s / p_i with p_i
the probability the team was drawn with (the env reports it), so feedback
that arrives after p has moved stays unbiased. It's Exp3 against itself, an
adversarial bandit, so the move net changing under it is fine.

The weights persist over the whole run. The draws are counted too (the
env's team_counts): their empirical distribution is the Nash estimate, as a
no-regret learner's average play is (Exp3 against itself in a symmetric
zero-sum game: every team's payoff against the average is at most 1/2 plus
the average regret). The current p can cycle; the counts are what converges.
"""

import numpy as np


class Exp3:
    def __init__(self, k: int, gamma: float = 0.1, eta: float = 0.0):
        """`eta` 0 takes Exp3's gamma / k."""
        self.k = k
        self.gamma = gamma
        self.eta = eta if eta > 0 else gamma / k
        self.log_w = np.zeros(k)
        self.rounds = 0

    def probs(self) -> np.ndarray:
        q = np.exp(self.log_w - self.log_w.max())
        return (1 - self.gamma) * q / q.sum() + self.gamma / self.k

    def update(self, team: np.ndarray, prob: np.ndarray, result: np.ndarray):
        """Ended games: team i32 [E, 2], prob f64 [E, 2] (each side's draw
        probability), result [E] P1's (1, 0, -1)."""
        if len(result) == 0:
            return
        s = (result.astype(np.float64) + 1) / 2
        reward = np.stack([s, 1 - s], 1)
        np.add.at(self.log_w, team.ravel(), self.eta * (reward / prob).ravel())
        self.log_w -= self.log_w.max()  # only differences matter
        self.rounds += team.size

    def state(self) -> dict:
        return dict(log_w=self.log_w.copy(), rounds=self.rounds, gamma=self.gamma, eta=self.eta)

    def load(self, state: dict):
        self.log_w = np.asarray(state["log_w"], dtype=np.float64).copy()
        self.rounds = int(state["rounds"])


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summary(exp3: Exp3, counts: np.ndarray, top: int = 5) -> dict:
    """Log lines: the effective number of teams (exp entropy) under the
    current p and under the empirical draws, and the empirical top teams."""
    p = exp3.probs()
    total = max(1, int(counts.sum()))
    emp = counts / total
    order = np.argsort(-emp)[:top]
    return {"teams/p_eff": float(np.exp(entropy(p))), "teams/p_max": float(p.max()),
            "teams/nash_eff": float(np.exp(entropy(emp))), "teams/draws": total,
            "teams/nash_top": [[int(i), float(emp[i])] for i in order]}
