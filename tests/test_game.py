import numpy as np
import pytest

from types import SimpleNamespace
from comal.game import PreferenceGame


def test_reference_preferences():
    P = np.array([[[0.5, 0.8], [0.2, 0.5]]])
    game = PreferenceGame(SimpleNamespace(preferences=P))
    np.testing.assert_array_equal(game.P, P)


def test_opponent_can_adapt_to_each_prompt():
    P = np.array([[0.5, 1], [0, 0.5]])
    game = PreferenceGame.from_matrix([P, P.T])
    a = [[1, 0], [1, 0]]
    b = [[0, 1], [1, 0]]
    np.testing.assert_allclose(game.win_rate(a, b, per_prompt=True), [1, 0.5])
    assert game.payoff(a, b) == -game.payoff(b, a) == 0.25
    assert game.payoff(a, a) == 0
    assert game.exploitability(b) == 0.5
    assert game[0].win_rate(a[0], b[0]) == 1
    with pytest.raises(ValueError):
        game.exploitability([[1, 1], [0, 1]])
    with pytest.raises(ValueError):
        PreferenceGame.from_matrix(np.eye(2))
