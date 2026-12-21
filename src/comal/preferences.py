import torch
from torch import nn

from .embeddings import DIM


def answer_features(embeddings):
    """Return one feature vector per prompt-answer pair."""
    v = torch.from_numpy(embeddings.responses)
    u = torch.from_numpy(embeddings.prompts)[:, None, :].expand_as(v)
    return torch.cat([u, v, (u - v).abs(), u * v], dim=-1)


def _mlp(input_size):
    return nn.Sequential(
        nn.Linear(input_size, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )


class BradleyTerry(nn.Module):
    def __init__(self):
        super().__init__()
        self.reward = _mlp(4 * DIM)

    def forward(self, h):
        """Return comparison logits of shape (batch, 4, 4)."""
        scores = self.reward(h)
        return scores - scores.transpose(1, 2)


class GeneralPreferenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair_score = _mlp(8 * DIM)

    def forward(self, h):
        """Score both orders with shared weights and subtract."""
        left = h[:, :, None, :].expand(-1, -1, h.size(1), -1)
        pairs = torch.cat([left, left.transpose(1, 2)], dim=-1)
        scores = self.pair_score(pairs).squeeze(-1)
        return scores - scores.transpose(1, 2)


@torch.inference_mode()
def predict_preferences(model, features, batch_size=64):
    model.eval()
    logits = torch.cat([model(batch) for batch in features.split(batch_size)])
    return logits.double().sigmoid().cpu().numpy()
