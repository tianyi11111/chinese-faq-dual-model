"""Siamese architectures from notebook cells 10 and 20 and CPU checkpoint loading."""

from pathlib import Path

import torch
from torch import Tensor, nn


class SiameseBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            input_size=embedding_dim, hidden_size=hidden_dim,
            batch_first=True, bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 * 4, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, tokens: Tensor) -> Tensor:
        _, (hidden, _) = self.encoder(self.embedding(tokens))
        return torch.cat([hidden[-2], hidden[-1]], dim=1)

    def score_encoded(self, question: Tensor, answer: Tensor) -> Tensor:
        features = torch.cat(
            [question, answer, torch.abs(question - answer), question * answer],
            dim=1,
        )
        return self.classifier(self.dropout(features)).squeeze(1)

    def forward(self, q1: Tensor, q2: Tensor) -> Tensor:
        return self.score_encoded(self.encode(q1), self.encode(q2))


class SiameseBiGRU(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.GRU(
            input_size=embedding_dim, hidden_size=hidden_dim,
            batch_first=True, bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, tokens: Tensor) -> Tensor:
        _, hidden = self.encoder(self.embedding(tokens))
        representation = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.dropout(representation)

    def score_encoded(self, question: Tensor, answer: Tensor) -> Tensor:
        features = torch.cat(
            [question, answer, torch.abs(question - answer), question * answer],
            dim=1,
        )
        return self.classifier(features).squeeze(-1)

    def forward(self, q1: Tensor, q2: Tensor) -> Tensor:
        return self.score_encoded(self.encode(q1), self.encode(q2))


SiameseModel = SiameseBiLSTM | SiameseBiGRU


def load_models(models_dir: Path, vocab_size: int, embedding_dim: int) -> dict[str, SiameseModel]:
    definitions = (
        ("Siamese BiLSTM", SiameseBiLSTM, "best_siamese_bilstm.pth"),
        ("Siamese BiGRU", SiameseBiGRU, "best_siamese_bigru.pth"),
    )
    models = {}
    for name, model_type, filename in definitions:
        path = models_dir / filename
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = model_type(vocab_size, embedding_dim)
        model.load_state_dict(state, strict=True)
        models[name] = model.eval()
    return models
