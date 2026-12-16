"""Score voice pairs with the trained Siamese model.

Compare two clips:
    python evaluate.py samples/speaker_a_1.wav samples/speaker_a_2.wav --plot

Accuracy and score distribution on a pair set written by train.py:
    python evaluate.py --pairs data/val_pairs.npy --labels data/val_labels.npy

Held-out speakers never seen in training (e.g. LibriSpeech test-clean):
    python evaluate.py --speakers data/LibriSpeech/test-clean --plot
"""

import argparse
import random
import tempfile
from pathlib import Path

import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from siamese import MFCCPairDataset, load_model, mfcc_from_wav, to_tensor

THRESHOLD = 0.5


def score_wavs(model, wav1: str, wav2: str) -> float:
    with torch.no_grad():
        return model(to_tensor(mfcc_from_wav(wav1)), to_tensor(mfcc_from_wav(wav2))).item()


def confidence_label(score: float) -> str:
    if score > 0.8:
        return "very confident: same speaker"
    if score > 0.6:
        return "likely same speaker"
    if score > 0.4:
        return "uncertain"
    return "very different speakers"


def plot_pair(wav1: str, wav2: str, score: float):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    for ax, path in zip(axes, (wav1, wav2)):
        librosa.display.specshow(mfcc_from_wav(path), cmap="viridis", ax=ax)
        ax.set_title(path)
    fig.suptitle(f"Similarity score: {score:.2f}")
    fig.tight_layout()
    plt.show()


def equal_error_rate(scores: np.ndarray, labels: np.ndarray) -> float:
    """Error rate at the threshold where false accepts equal false rejects."""
    best = 1.0
    for t in np.unique(scores):
        far = np.mean(scores[labels == 0] >= t)
        frr = np.mean(scores[labels == 1] < t)
        best = min(best, max(far, frr))
    return float(best)


def evaluate_pairs(model, pairs_path: str, labels_path: str, plot: bool, plot_path: str | None = None):
    loader = DataLoader(MFCCPairDataset(pairs_path, labels_path), batch_size=64)
    scores, labels = [], []
    with torch.no_grad():
        for x1, x2, y in loader:
            scores += model(x1, x2).squeeze(1).tolist()
            labels += y.squeeze(1).int().tolist()
    scores, labels = np.array(scores), np.array(labels)

    accuracy = np.mean((scores > THRESHOLD) == labels.astype(bool))
    print(f"Accuracy @ {THRESHOLD}: {100 * accuracy:.2f}% on {len(labels)} pairs")
    print(f"Equal error rate: {100 * equal_error_rate(scores, labels):.2f}%")

    if plot or plot_path:
        plt.figure(figsize=(7, 4))
        plt.hist(scores[labels == 1], bins=25, alpha=0.6, label="Same speaker")
        plt.hist(scores[labels == 0], bins=25, alpha=0.6, label="Different speaker")
        plt.axvline(THRESHOLD, color="k", linestyle="--", linewidth=1)
        plt.xlabel("Similarity score")
        plt.ylabel("Pairs")
        plt.title("Score distribution on held-out speakers")
        plt.legend()
        plt.tight_layout()
        if plot_path:
            plt.savefig(plot_path, dpi=120)
        if plot:
            plt.show()


def evaluate_speakers(model, root: str, plot: bool, plot_path: str | None, seed: int = 0):
    from train import load_speakers, make_pairs

    speakers = load_speakers(Path(root))
    pairs, labels = make_pairs(speakers, pairs_per_speaker=50, rng=random.Random(seed))
    print(f"{len(speakers)} speakers, {len(labels)} pairs from {root}")
    with tempfile.TemporaryDirectory() as tmp:
        np.save(f"{tmp}/pairs.npy", pairs)
        np.save(f"{tmp}/labels.npy", labels)
        evaluate_pairs(model, f"{tmp}/pairs.npy", f"{tmp}/labels.npy", plot, plot_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wavs", nargs="*", help="two audio clips to compare")
    parser.add_argument("--pairs", help="pairs .npy written by train.py")
    parser.add_argument("--labels", help="labels .npy written by train.py")
    parser.add_argument("--speakers", help="folder of held-out speakers to build pairs from")
    parser.add_argument("--model", default="siamese_model.pth")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--save-plot", help="write the score histogram to this image file")
    args = parser.parse_args()

    model = load_model(args.model)
    if args.speakers:
        evaluate_speakers(model, args.speakers, args.plot, args.save_plot)
    elif args.pairs and args.labels:
        evaluate_pairs(model, args.pairs, args.labels, args.plot, args.save_plot)
    elif len(args.wavs) == 2:
        score = score_wavs(model, *args.wavs)
        verdict = "SAME speaker" if score > THRESHOLD else "DIFFERENT speakers"
        print(f"Score {score:.4f} -> {verdict} ({confidence_label(score)})")
        if args.plot:
            plot_pair(*args.wavs, score)
    else:
        parser.error("pass two audio files, or --pairs and --labels")


if __name__ == "__main__":
    main()
