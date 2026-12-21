import numpy as np
from scipy.optimize import linprog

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
