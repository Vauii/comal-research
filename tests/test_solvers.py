import numpy as np

from comal.game import PreferenceGame
from comal.solvers import COMAL, LPSolver


def test_mixed_and_pure_equilibria():
    cycle = [[0.5, 0.1, 0.8], [0.9, 0.5, 0.1], [0.2, 0.9, 0.5]]
    dominant = [[0.5, 1, 1], [0, 0.5, 1], [0, 0, 0.5]]
    game = PreferenceGame.from_matrix([cycle, dominant])
    pi = LPSolver().solve(game)
    np.testing.assert_allclose(pi[0], np.array([4, 3, 4]) / 11)
    np.testing.assert_allclose(pi[1], [1, 0, 0])
    np.testing.assert_allclose(game.exploitability(pi, per_prompt=True), 0, atol=1e-10)


def test_comal_reference_updates():
    game = PreferenceGame.from_matrix([[0.5, 1], [0, 0.5]])
    for K in (1, 2, 4):
        solver = COMAL(eta=1, tau=0.5, K=K, steps=4)
        history = list(solver.iterate(game))
        assert len(history) == 5
        np.testing.assert_allclose(history[0], [[0.5, 0.5]])
        # In this game the win-rate difference is always 0.5.
        log_odds = (4 // K) * (1 - 0.5 ** K)
        np.testing.assert_allclose(history[-1][0, 0], 1 / (1 + np.exp(-log_odds)))
        np.testing.assert_allclose(solver.solve(game), history[-1])


def test_mwu_equals_unregularized_update():
    game = PreferenceGame.from_matrix([[.5, .1, .8], [.9, .5, .1], [.2, .9, .5]])
    mwu = COMAL(K=1, steps=20)
    unregularized = COMAL(K=20, tau=0, steps=20)
    np.testing.assert_allclose(list(mwu.iterate(game)), list(unregularized.iterate(game)))
