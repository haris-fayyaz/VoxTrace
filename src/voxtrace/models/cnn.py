"""Small convolutional network that classifies log-mel spectrograms."""

import itertools

import numpy as np
import torch
from torch import nn

CONV_CHANNELS = (1, 16, 32, 64, 128)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """3x3 convolution, batch norm, ReLU, then halve the height and width."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class LogMelCnn(nn.Module):
    """Four convolution blocks, global average pooling, and one output logit.

    Input is a batch of log-mel spectrograms with shape ``(batch, n_mels, n_frames)``.
    Normalisation statistics from the training data are stored inside the model, so
    a saved model needs no separate preprocessing step. The output is a logit: positive
    values lean towards *spoof*.
    """

    input_mean: torch.Tensor
    input_std: torch.Tensor

    def __init__(self, dropout: float, input_mean: float, input_std: float) -> None:
        super().__init__()
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.feature_extractor = nn.Sequential(
            *[_conv_block(i, o) for i, o in itertools.pairwise(CONV_CHANNELS)]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(CONV_CHANNELS[-1], 1)
        )

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """Return one logit per spectrogram."""
        normalised = (spectrogram - self.input_mean) / self.input_std
        pooled = self.pool(self.feature_extractor(normalised.unsqueeze(1)))
        logits: torch.Tensor = self.classifier(pooled).squeeze(1)
        return logits


def predict_spoof_probabilities(
    model: LogMelCnn, log_mel: np.ndarray, batch_size: int = 256
) -> np.ndarray:
    """Return the spoof probability of every spectrogram, computed in batches."""
    device = next(model.parameters()).device
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(log_mel), batch_size):
            batch = torch.from_numpy(log_mel[start : start + batch_size]).float().to(device)
            probabilities.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(probabilities)
