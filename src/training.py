"""training.py: Train and load the emotion classifier (WeightedSER) on WavLM embeddings.

Core idea:
Instead of using only the last transformer layer of WavLM, WeightedSER learns one weight
per layer (0..24). Middle layers (around L9-L13) carry the strongest prosody and emotion
cues, substantially improving test macro-F1 compared to the final layer alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm import tqdm

from data import class_weights, labels

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "data" / "processed"
CKPT = ROOT / "checkpoints" / "model.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    """Compute (average loss, macro F1) on a validation or test DataLoader."""
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        preds.extend(logits.argmax(dim=1).tolist())
        targets.extend(y.tolist())
    f1 = f1_score(targets, preds, average="macro")
    return total_loss / max(len(targets), 1), float(f1)


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed embeddings and labels ('train', 'val', or 'test')."""
    d = np.load(EMB / f"emb_{name}.npz")
    return d["X"].astype(np.float32), d["y"]


def load_split_full(name: str) -> dict[str, np.ndarray]:
    """Load embeddings along with speaker and corpus metadata for CV and corpus balancing."""
    d = np.load(EMB / f"emb_{name}.npz")
    return {
        "X": d["X"].astype(np.float32),
        "y": d["y"].astype(np.int64),
        "speaker": d["speaker"],
        "corpus": d["corpus"],
    }


class WeightedSER(nn.Module):
    """Mixes all WavLM layers via learned softmax weights and classifies with a 2-layer MLP."""

    def __init__(self, n_layers: int = 25, hidden: int = 1024, n_classes: int = 7, dropout: float = 0.3): # We use the create a (sub)-model from the orignal wavlm model which directly connects to the actual parameters (from model in hugging face) and from there the SER model is been fine tuned.
        # More explanation in the readme.md
        super().__init__()
        # Initialized to zeros so softmax starts with a uniform 1/n_layers weighting
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        """Return normalized layer importance weights (sum = 1) for analysis and UI plots."""
        return torch.softmax(self.layer_w, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.layer_weights()
        # Weighted sum across the layer axis: (B, 25, D) -> (B, D)
        pooled = (x * w[None, :, None]).sum(dim=1)
        return self.head(pooled)


def load_checkpoint(
    ckpt_path: str | Path = CKPT,
    map_location: str = "cpu",
) -> tuple[WeightedSER, dict]:
    """Load a saved checkpoint without requiring processed training data on disk."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    n_layers, hidden = ckpt["mean"].shape[1], ckpt["mean"].shape[2]
    ckpt_labels = ckpt.get("labels", labels)
    model = WeightedSER(n_layers=n_layers, hidden=hidden, n_classes=len(ckpt_labels))
    model.load_state_dict(ckpt["model"])
    model.to(map_location).eval()
    return model, ckpt


def make_loader(X: np.ndarray, y: np.ndarray, shuffle: bool, batch_size: int = 64) -> DataLoader:
    """Wrap NumPy arrays in a PyTorch DataLoader."""
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_weighted_ser(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    patience: int = 12,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
    dropout: float = 0.35,
    label_smoothing: float = 0.05,
    feat_noise: float = 0.15,
    corpus_train: np.ndarray | None = None,
    tess_weight: float = 0.35,
    seed: int = 42,
    save_path: Path | None = CKPT,
) -> tuple[WeightedSER, np.ndarray, np.ndarray, float]:
    """Train WeightedSER with strict train-only standardization, regularization, and early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit mean and std strictly on the training split to prevent data leakage
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    train_ds = TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train).long())
    # TESS accounts for ~80% of clips from only 2 speakers -> mild downweighting preserves RAVDESS diversity
    if corpus_train is not None and tess_weight < 1.0:
        sample_w = np.where(corpus_train == "tess", tess_weight, 1.0).astype(np.float64)
        sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    val_loader = make_loader(X_val_n, y_val, shuffle=False)

    n_layers, hidden = X_train.shape[1], X_train.shape[2]
    model = WeightedSER(n_layers=n_layers, hidden=hidden, n_classes=len(labels), dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(pd.DataFrame({"label": y_train})).to(device),
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1, wait, best_state = 0.0, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch:02d}", leave=False):
            x, y = x.to(device), y.to(device)
            # Mild Gaussian noise in embedding space reduces overfitting to clean studio clips
            if feat_noise > 0:
                x = x + torch.randn_like(x) * feat_noise
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        scheduler.step()

        val_loss, val_f1 = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch:2d} | val loss {val_loss:.3f} | val F1 {val_f1:.3f}")

        if val_f1 > best_f1:
            best_f1, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if save_path is not None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model": best_state,
                        "labels": labels,
                        "mean": mean,
                        "std": std,
                        "val_f1": val_f1,
                    },
                    save_path,
                )
        else:
            wait += 1
            if wait >= patience:
                print("Early Stopping")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, best_f1


if __name__ == "__main__":
    tr = load_split_full("train")
    va = load_split_full("val")
    model, _, _, best_f1 = train_weighted_ser(
        tr["X"], tr["y"], va["X"], va["y"], corpus_train=tr["corpus"], save_path=CKPT
    )
    print("Best Val-F1:", round(best_f1, 3))
    print("Layer weights:", model.layer_weights().detach().cpu().numpy().round(3))
