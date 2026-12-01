"""training.py: Trainiert und lädt den Emotion-Classifier (WeightedSER) auf WavLM-Embeddings.

Kernidee:
Statt nur die letzte Transformer-Schicht von WavLM zu verwenden, lernt WeightedSER
ein Gewicht pro Schicht (0..24). Die mittleren Schichten (ca. L9–L13) enthalten am meisten
Prosodie-/Emotionsinformation und steigern die Test-Macro-F1 deutlich gegenüber der letzten Schicht.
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
CKPT = ROOT / "checkpoints" / "ser.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    """Berechnet (Durchschnitts-Loss, Macro-F1) auf einem Validation-/Test-Loader."""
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
    """Lädt vorberechnete Embeddings und Labels ('train', 'val' oder 'test')."""
    d = np.load(EMB / f"emb_{name}.npz")
    return d["X"].astype(np.float32), d["y"]


def load_split_full(name: str) -> dict[str, np.ndarray]:
    """Lädt Embeddings inkl. Sprecher- und Korpus-Metadaten für Cross-Validation & Balancierung."""
    d = np.load(EMB / f"emb_{name}.npz")
    return {
        "X": d["X"].astype(np.float32),
        "y": d["y"].astype(np.int64),
        "speaker": d["speaker"],
        "corpus": d["corpus"],
    }


class WeightedSER(nn.Module):
    """Kombiniert alle WavLM-Schichten über gelernte Softmax-Gewichte und klassifiziert per MLP."""

    def __init__(self, n_layers: int = 25, hidden: int = 1024, n_classes: int = 7, dropout: float = 0.3):
        super().__init__()
        # Startwert 0 -> Softmax ergibt zu Beginn Gleichverteilung (1/25 pro Schicht)
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def layer_weights(self) -> torch.Tensor:
        """Normalisierte Schichtgewichte (Summe = 1) für Analyse & UI-Visualisierung."""
        return torch.softmax(self.layer_w, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.layer_weights()
        # Gewichtete Summe über die Schicht-Achse: (B, 25, D) -> (B, D)
        pooled = (x * w[None, :, None]).sum(dim=1)
        return self.head(pooled)


def load_checkpoint(
    ckpt_path: str | Path = CKPT,
    map_location: str = "cpu",
) -> tuple[WeightedSER, dict]:
    """Lädt einen gespeicherten Checkpoint ohne Zugriff auf Trainingsdaten auf der Festplatte."""
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    n_layers, hidden = ckpt["mean"].shape[1], ckpt["mean"].shape[2]
    ckpt_labels = ckpt.get("labels", labels)
    model = WeightedSER(n_layers=n_layers, hidden=hidden, n_classes=len(ckpt_labels))
    model.load_state_dict(ckpt["model"])
    model.to(map_location).eval()
    return model, ckpt


def make_loader(X: np.ndarray, y: np.ndarray, shuffle: bool, batch_size: int = 64) -> DataLoader:
    """Verpackt NumPy-Arrays in einen PyTorch-DataLoader."""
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
    """Trainiert WeightedSER mit strikter Train-Standardisierung, Regularisierung & Early Stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    #Mittelwert & Std nur aus Training berechnen, um Data-Leakage zu vermeiden
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    train_ds = TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train).long())
    # TESS umfasst ~80 % der Clips bei nur 2 Sprecherinnen -> sanftes Downweighting stärkt RAVDESS-Vielfalt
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
            # Leichtes Gauss-Rauschen im Embedding-Raum reduziert Overfitting auf saubere Studio-Clips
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
