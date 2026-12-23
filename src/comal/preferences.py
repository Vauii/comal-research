import torch
from torch import nn

from .embeddings import DIM


def answer_features(embeddings, data=None):
    """Return one feature vector per prompt-answer pair."""
    v = torch.from_numpy(embeddings.responses)
    u = torch.from_numpy(embeddings.prompts)[:, None, :].expand_as(v)
    parts = [u, v, (u - v).abs(), u * v]
    if data is not None:
        lengths = torch.tensor([[len(y) for y in row.responses] for row in data])
        values = torch.log1p(lengths.float())
        train = values[data.indices["train"]]
        scaled = (values - train.mean()) / train.std(correction=0).clamp_min(1e-8)
        parts.append(scaled.unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def _mlp(input_size, hidden, dropout):
    first, second = hidden
    return nn.Sequential(
        nn.Linear(input_size, first),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(first, second),
        nn.ReLU(),
        nn.Linear(second, 1),
    )


class BradleyTerry(nn.Module):
    def __init__(self, input_size=4 * DIM, hidden=(256, 64), dropout=0.2):
        super().__init__()
        self.reward = _mlp(input_size, hidden, dropout)

    def forward(self, h):
        """Return comparison logits of shape (batch, 4, 4)."""
        scores = self.reward(h)
        return scores - scores.transpose(1, 2)


class GeneralPreferenceModel(nn.Module):
    def __init__(self, input_size=4 * DIM, hidden=(256, 64), dropout=0.2):
        super().__init__()
        self.pair_score = _mlp(2 * input_size, hidden, dropout)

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


def load_judge(architecture, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = architecture(checkpoint["input_size"], checkpoint["hidden"], checkpoint.get("dropout", 0.2))
    model.load_state_dict(checkpoint["state"])
    return model.eval()


def text_features(embeddings, data):
    """Add prompt relevance, vocabulary diversity and formatting features."""
    import re

    word = re.compile(r"\w+")
    rows = []
    for row in data:
        prompt = set(word.findall(row.prompt.lower()))
        answers = []
        for response in row.responses:
            tokens = word.findall(response.lower())
            unique = set(tokens)
            shared = len(prompt & unique)
            answers.append([
                shared / max(len(prompt), 1),
                shared / max(len(unique), 1),
                len(unique) / max(len(tokens), 1),
                len(response) / max(len(row.prompt), 1),
                response.count("\n"),
                response.count("`"),
                response.count("*"),
                response.count(":"),
            ])
        rows.append(answers)

    values = torch.log1p(torch.tensor(rows, dtype=torch.float32))
    u = torch.from_numpy(embeddings.prompts)[:, None, :]
    v = torch.from_numpy(embeddings.responses)
    cosine = (u * v).sum(dim=-1, keepdim=True)
    values = torch.cat([values, cosine], dim=-1)
    train = values[data.indices["train"]]
    scaled = (values - train.mean((0, 1))) / train.std((0, 1), correction=0).clamp_min(1e-8)
    return torch.cat([answer_features(embeddings, data), scaled], dim=-1)


class MeanLogits(nn.Module):
    """Average logits so that a BT ensemble still defines a single ranking."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, h):
        return torch.stack([model(h) for model in self.models]).mean(0)
