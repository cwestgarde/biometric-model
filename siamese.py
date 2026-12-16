"""Siamese CNN for speaker verification on MFCC features."""

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

SAMPLE_RATE = 16000
N_MFCC = 13
N_FRAMES = 100  # ~3.2 s of audio at librosa's default hop length


def fix_length(mfcc: np.ndarray, n_frames: int = N_FRAMES) -> np.ndarray:
    """Crop or zero-pad an (n_mfcc, T) matrix to exactly n_frames columns."""
    if mfcc.shape[1] >= n_frames:
        return mfcc[:, :n_frames]
    return np.pad(mfcc, ((0, 0), (0, n_frames - mfcc.shape[1])), mode="constant")


def mfcc_from_wav(path: str) -> np.ndarray:
    audio, _ = librosa.load(path, sr=SAMPLE_RATE)
    return fix_length(librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC))


def to_tensor(mfcc: np.ndarray) -> torch.Tensor:
    """(n_mfcc, T) -> (1, 1, n_mfcc, T) float tensor."""
    return torch.tensor(mfcc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)


class MFCCEmbeddingNet(nn.Module):
    """Maps a 1x13x100 MFCC "image" to a 128-d speaker embedding."""

    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # 13x100 -> pool -> 6x50 -> pool -> 3x25
        self.fc1 = nn.Linear(64 * 3 * 25, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        return self.fc1(x.flatten(1))


class SiameseNet(nn.Module):
    """Shared-weight embedding of both inputs, scored on |e1 - e2|.

    Output is a probability that the two clips come from the same speaker.
    """

    def __init__(self, embedding_net: MFCCEmbeddingNet):
        super().__init__()
        self.embedding_net = embedding_net
        self.fc = nn.Linear(128, 1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        e1 = self.embedding_net(x1)
        e2 = self.embedding_net(x2)
        return torch.sigmoid(self.fc(torch.abs(e1 - e2)))


class MFCCPairDataset(Dataset):
    """Pairs saved by train.py: pairs.npy is (N, 2, 13, T), labels.npy is (N,)."""

    def __init__(self, pairs_path: str, labels_path: str):
        self.pairs = np.load(pairs_path)
        self.labels = np.load(labels_path).astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        a, b = (torch.tensor(fix_length(m), dtype=torch.float32).unsqueeze(0) for m in self.pairs[i])
        return a, b, torch.tensor([self.labels[i]])


def load_model(path: str = "siamese_model.pth") -> SiameseNet:
    model = SiameseNet(MFCCEmbeddingNet())
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
