import numpy as np

from comal.game import PreferenceGame
from comal.solvers import LPSolver


def test_mixed_and_pure_equilibria():
    cycle = [[0.5, 0.1, 0.8], [0.9, 0.5, 0.1], [0.2, 0.9, 0.5]]
    dominant = [[0.5, 1, 1], [0, 0.5, 1], [0, 0, 0.5]]
    game = PreferenceGame.from_matrix([cycle, dominant])
    pi = LPSolver().solve(game)
    np.testing.assert_allclose(pi[0], np.array([4, 3, 4]) / 11)
    np.testing.assert_allclose(pi[1], [1, 0, 0])
    np.testing.assert_allclose(game.exploitability(pi, per_prompt=True), 0, atol=1e-10)
