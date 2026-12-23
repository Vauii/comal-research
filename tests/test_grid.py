import numpy as np
import torch

from comal.game import PreferenceGame
from comal.preferences import GeneralPreferenceModel, load_judge
from comal.training import search_judge, search_policy


def test_judge_grid_restores_selected_configuration(tmp_path):
    torch.manual_seed(3)
    x = torch.randn(10, 4, 5)
    p = (x[:, :, None, 0] - x[:, None, :, 0]).sigmoid()
    splits = {"train": np.arange(8), "validation": np.arange(8, 10)}
    runs = search_judge(GeneralPreferenceModel, x, p, splits, tmp_path,
                        [(8, 4)], [0.01], dropouts=[0.1, 0.3])
    assert len(runs) == 2
    best = min(runs, key=lambda trial: trial["loss"])
    model = load_judge(GeneralPreferenceModel, tmp_path / "best.pt")
    assert model.pair_score[2].p == best["dropout"]
    i, j = torch.triu_indices(4, 4, 1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        model(x[8:])[:, i, j], p[8:, i, j])
    np.testing.assert_allclose(loss.item(), best["loss"], atol=1e-6)


def test_policy_grid_ranks_paired_runs():
    x = torch.randn(10, 4, 5)
    p = (x[:, :, None, 0] - x[:, None, :, 0]).sigmoid()
    game = PreferenceGame.from_matrix(p[8:].double().numpy())
    runs = search_policy(x[:8], {"a": p[:8], "b": p[:8]}, x[8:], game,
                         [(8, 4), (6, 3)], [0.01], [4, 8], steps=2)
    assert len(runs) == 4
    means = [run["mean"] for run in runs]
    assert means == sorted(means)
    for run in runs:
        assert run["gaps"]["a"] == run["gaps"]["b"] == run["mean"]
