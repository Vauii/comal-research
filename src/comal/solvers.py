import numpy as np
from scipy.optimize import linprog
from scipy.special import log_softmax

from .game import PreferenceGame


class LPSolver:
    """Find a policy holding every pure opponent to at most 50% win rate."""

    def solve(self, game: PreferenceGame) -> np.ndarray:
        n, m, _ = game.P.shape
        policy = np.empty((n, m))
        objective = np.zeros(m)
        limits = np.full(m, 0.5)
        normalization = np.ones((1, m))
        for index, P in enumerate(game.P):
            result = linprog(
                objective, A_ub=P, b_ub=limits,
                A_eq=normalization, b_eq=[1.0], bounds=(0, None), method="highs",
                options={"primal_feasibility_tolerance": 1e-9},
            )
            if not result.success:
                raise RuntimeError(f"LP failed at prompt {index}: {result.message}")
            row = np.maximum(result.x, 0)
            policy[index] = row / row.sum()
        return policy


class COMAL:
    """Tabular COMAL with a uniform start and K updates per reference policy."""

    def __init__(self, eta=0.3, tau=0.1, K=25, steps=1000):
        if eta <= 0 or tau < 0 or K < 1 or steps < 1:
            raise ValueError("Require eta > 0, tau >= 0 and positive K and steps")
        self.eta = eta
        self.tau = tau
        self.K = K
        self.steps = steps

    def iterate(self, game: PreferenceGame):
        """Yield the initial policy and each subsequent iterate, in order."""
        n, m, _ = game.P.shape
        policy = np.full((n, m), 1.0 / m)
        log_policy = np.log(policy)
        yield policy

        for step in range(self.steps):
            # K=1 cancels the KL term (MWU). K=steps keeps the initial reference.
            if step % self.K == 0:
                log_ref = log_policy
            win_rates = np.einsum("nij,nj->ni", game.P, policy)
            gradient = win_rates - self.tau * (log_policy - log_ref)
            logits = log_policy + self.eta * gradient
            log_policy = log_softmax(logits, axis=1)
            policy = np.exp(log_policy)
            yield policy

    def solve(self, game: PreferenceGame) -> np.ndarray:
        for policy in self.iterate(game):
            pass
        return policy
