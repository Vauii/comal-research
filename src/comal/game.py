import numpy as np

from .data import UltraFeedbackDataset


class PreferenceGame:
    """P[n, i, j] is the probability that answer i beats j for prompt n."""

    def __init__(self, data: UltraFeedbackDataset):
        self.P = data.preferences

    @classmethod
    def from_matrix(cls, matrix):
        """Accept a synthetic game or the predictions of a learned judge."""
        P = np.asarray(matrix, dtype=float)
        if P.ndim == 2:
            P = P[None, :, :]
        if P.ndim != 3 or P.shape[1] != P.shape[2] or not P.size:
            raise ValueError("Expected (N, M, M) or (M, M)")
        if np.any((P < 0) | (P > 1)) or not np.allclose(P + P.swapaxes(1, 2), 1):
            raise ValueError("Expected complementary probabilities in [0, 1]")
        game = cls.__new__(cls)
        game.P = P
        return game

    def __getitem__(self, indices):
        return self.from_matrix(self.P[indices])

    def _policy(self, pi):
        pi = np.asarray(pi, dtype=float)
        if pi.ndim == 1 and len(self.P) == 1:
            pi = pi[None, :]
        if pi.shape != self.P.shape[:2]:
            raise ValueError(f"Expected policy shape {self.P.shape[:2]}")
        if np.any(pi < 0) or not np.allclose(pi.sum(axis=1), 1):
            raise ValueError("Expected one probability distribution per prompt")
        return pi

    def win_rate(self, pi1, pi2, *, per_prompt=False):
        rates = np.einsum("ni,nij,nj->n", self._policy(pi1), self.P, self._policy(pi2))
        return rates if per_prompt else rates.mean()

    def payoff(self, pi1, pi2, *, per_prompt=False):
        return self.win_rate(pi1, pi2, per_prompt=per_prompt) - 0.5

    def exploitability(self, pi, *, per_prompt=False):
        opponent_rates = np.einsum("nij,nj->ni", self.P, self._policy(pi))
        gaps = opponent_rates.max(axis=1) - 0.5
        return gaps if per_prompt else gaps.mean()
