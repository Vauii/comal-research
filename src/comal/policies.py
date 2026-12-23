import torch
from torch import nn


class NeuralPolicy(nn.Module):
    """Score each answer in the context of the whole candidate set."""

    def __init__(self, input_size, hidden=(256, 64)):
        super().__init__()
        first, second = hidden
        self.encoder = nn.Sequential(
            nn.Linear(input_size, first), nn.ReLU(),
            nn.Linear(first, second), nn.ReLU(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(2 * second, second), nn.ReLU(),
            nn.Linear(second, 1),
        )
        # Equal initial logits give a uniform policy for every prompt.
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, features):
        encoded = self.encoder(features)
        context = encoded.mean(dim=1, keepdim=True).expand_as(encoded)
        return self.scorer(torch.cat([encoded, context], dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def predict(self, features, batch_size=256):
        self.eval()
        logits = torch.cat([self(batch) for batch in features.split(batch_size)])
        return logits.softmax(dim=-1).cpu().numpy()
