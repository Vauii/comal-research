import numpy as np
import torch

from comal.game import PreferenceGame
from comal.policies import NeuralPolicy
from comal.solvers import COMAL
from comal.training import fit_policy, policy_targets


def test_targets_match_tabular_comal():
    game = PreferenceGame.from_matrix([[.5, .1, .8], [.9, .5, .1], [.2, .9, .5]])
    P = torch.from_numpy(game.P)
    for K in (1, 5, 20, 40):
        trajectory = COMAL(steps=40, K=K).iterate(game)
        log_pi = torch.from_numpy(next(trajectory)).log()
        for step, expected in enumerate(trajectory):
            if step % K == 0:
                log_ref = log_pi
            target = policy_targets(log_pi, log_ref, P, eta=.3, tau=.1)
            np.testing.assert_allclose(target.numpy(), expected, atol=1e-12)
            log_pi = target.log()


def test_uniform_start_and_answer_permutation():
    torch.manual_seed(42)
    model = NeuralPolicy(8)
    features = torch.randn(10, 4, 8)
    np.testing.assert_allclose(model.predict(features), .25)
    scores = features[:, :, 0]
    P = (scores.unsqueeze(2) - scores.unsqueeze(1)).sigmoid()
    for _ in fit_policy(model, features, P, K=2, steps=3, batch_size=5):
        pass
    pi = model.predict(features)
    assert not np.allclose(pi, .25)
    order = [2, 1, 3, 0]
    np.testing.assert_allclose(model.predict(features[:, order]), pi[:, order], atol=1e-6)
