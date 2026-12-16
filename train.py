"""Train the Siamese speaker-verification model.

Expects one folder per speaker (clips may be nested), e.g. LibriSpeech:

    data/LibriSpeech/dev-clean/174/50561/174-50561-0001.flac
    data/LibriSpeech/dev-clean/251/...

    python train.py --speakers data/LibriSpeech/dev-clean --epochs 20

Balanced same/different-speaker pairs are built from the clips, split by
speaker into train/validation sets (so validation voices are never seen in
training), and saved to data/ so evaluate.py can reuse them.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from siamese import MFCCEmbeddingNet, MFCCPairDataset, SiameseNet, mfcc_from_wav

AUDIO_EXTS = {".wav", ".flac", ".mp3"}


def load_speakers(root: Path, max_clips: int = 40) -> dict[str, list[np.ndarray]]:
    speakers = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in AUDIO_EXTS)[:max_clips]
        if len(files) >= 2:
            speakers[folder.name] = [mfcc_from_wav(str(f)) for f in files]
    return speakers


def make_pairs(speakers: dict[str, list[np.ndarray]], pairs_per_speaker: int, rng: random.Random):
    names = list(speakers)
    pairs, labels = [], []
    for name in names:
        clips = speakers[name]
        others = [n for n in names if n != name]
        for _ in range(pairs_per_speaker):
            a, b = rng.sample(clips, 2)
            pairs.append((a, b))
            labels.append(1)
            pairs.append((rng.choice(clips), rng.choice(speakers[rng.choice(others)])))
            labels.append(0)
    return np.stack([np.stack(p) for p in pairs]), np.array(labels, dtype=np.float32)


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x1, x2, y in loader:
            out = model(x1, x2)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += ((out > 0.5).float() == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speakers", default="data/LibriSpeech/dev-clean")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--model", default="siamese_model.pth")
    parser.add_argument("--pairs-per-speaker", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    speakers = load_speakers(Path(args.speakers))
    if len(speakers) < 4:
        raise SystemExit(f"need at least 4 speakers with 2+ clips each, found {len(speakers)}")
    names = list(speakers)
    rng.shuffle(names)
    n_val = max(2, int(len(names) * args.val_fraction))
    splits = {"val": names[:n_val], "train": names[n_val:]}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    loaders = {}
    for split, split_names in splits.items():
        pairs, labels = make_pairs({n: speakers[n] for n in split_names}, args.pairs_per_speaker, rng)
        np.save(out_dir / f"{split}_pairs.npy", pairs)
        np.save(out_dir / f"{split}_labels.npy", labels)
        dataset = MFCCPairDataset(str(out_dir / f"{split}_pairs.npy"), str(out_dir / f"{split}_labels.npy"))
        loaders[split] = DataLoader(dataset, batch_size=32, shuffle=split == "train")
        print(f"{split}: {len(split_names)} speakers, {len(labels)} pairs")

    model = SiameseNet(MFCCEmbeddingNet())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCELoss()
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["val"], loss_fn)
        print(f"epoch {epoch:3d}  train loss {train_loss:.4f} acc {train_acc:.3f}  "
              f"val loss {val_loss:.4f} acc {val_acc:.3f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.model)
    print(f"Best validation accuracy {best_acc:.3f}, saved {args.model}")


if __name__ == "__main__":
    main()
