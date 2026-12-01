"""extract.py: Berechnet WavLM-Large-Embeddings einmalig und speichert sie als .npz.

Unterstützt sowohl klassisches Mean-Pooling ('mean', 1024-dim, kompatibel mit bestehenden Checkpoints)
als auch maskiertes Mean+Std-Statistik-Pooling ('stats', 2048-dim), um Dynamik-Spitzen bei
'fear', 'happy' und 'surprise' besser zu erhalten.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import WavLMModel

from data import EmotionDataset, build_metadata, own_path, ravdess_path, split, tess_path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def extract_batch(
    encoder: WavLMModel,
    x: torch.Tensor,
    pooling: str = "mean",
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Wandelt normierte Audio-Batches (B, L) in Schicht-Embeddings (B, 25, D) um."""
    out = encoder(x, attention_mask=attention_mask, output_hidden_states=True)
    h = torch.stack(out.hidden_states, dim=1)  # (B, 25, T, 1024) für WavLM-Large

    if attention_mask is not None and hasattr(encoder, "_get_feature_vector_attention_mask"):
        # Nur echte Sprach-Frames berücksichtigen, damit Zero-Padding das Ergebnis nicht verwässert
        frame_mask = encoder._get_feature_vector_attention_mask(h.shape[2], attention_mask)
        mask = frame_mask[:, None, :, None].to(h.dtype)
        denom = mask.sum(dim=2).clamp(min=1.0)
        mean = (h * mask).sum(dim=2) / denom
        if pooling == "stats":
            var = ((h - mean.unsqueeze(2)) ** 2 * mask).sum(dim=2) / denom
            std = torch.sqrt(var.clamp(min=1e-6))
            return torch.cat([mean, std], dim=-1)  # (B, 25, 2048)
        return mean  # (B, 25, 1024)

    mean = h.mean(dim=2)
    if pooling == "stats":
        std = h.std(dim=2, unbiased=False)
        return torch.cat([mean, std], dim=-1)
    return mean


def extract_split(
    encoder: WavLMModel,
    df,
    name: str,
    batch_size: int = 16,
    augment_copies: int = 0,
    pooling: str = "mean",
    out_prefix: str = "emb",
) -> None:
    """Extrahiert Embeddings für einen Split inkl. optionaler augmentierter Trainingskopien."""
    # Erste Runde immer sauber (augment=False); weitere Kopien mit Mikrofon-/Rausch-Augmentation
    passes = [("clean", False)] + [(f"aug_{i + 1}", True) for i in range(augment_copies)]
    feats, ys, speakers, corpora = [], [], [], []

    for tag, aug in passes:
        # shuffle=False ist Pflicht, damit die Reihenfolge exakt zu den Zeilen in df passt
        loader = DataLoader(EmotionDataset(df, augment=aug), batch_size=batch_size, shuffle=False)
        for x, _ in tqdm(loader, desc=f"{name} ({tag})"):
            # Aktive Nicht-Null-Samples als Maske ableiten, falls am Ende gepaddet wurde
            mask = (x.abs() > 1e-6).long().to(device)
            # Mindestens das erste Frame aktiv halten, falls ein Clip komplett still ist
            mask[:, : min(800, mask.shape[1])] = 1
            feats.append(
                extract_batch(encoder, x.to(device), pooling=pooling, attention_mask=mask)
                .cpu()
                .numpy()
            )
        ys.append(df["label"].to_numpy())
        speakers.append(df["speaker"].to_numpy().astype(str))
        corpora.append(df["corpus"].to_numpy().astype(str))

    X = np.concatenate(feats)
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / f"{out_prefix}_{name}.npz"
    np.savez(
        out_file,
        X=X,
        y=np.concatenate(ys),
        speaker=np.concatenate(speakers),
        corpus=np.concatenate(corpora),
    )
    print(f"Gespeichert: {out_file.name} -> {X.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WavLM-Large Embeddings extrahieren")
    parser.add_argument("--augment-copies", type=int, default=2, help="Zusätzliche augmentierte Kopien für train")
    parser.add_argument("--pooling", choices=["mean", "stats"], default="mean", help="mean (1024) oder stats (2048)")
    parser.add_argument("--prefix", default="emb", help="Dateiname-Präfix unter data/processed/")
    args = parser.parse_args()

    encoder = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device).eval()
    df = build_metadata(ravdess_path, tess_path, own_path)
    train_df, val_df, test_df = split(df)

    for split_name, split_df, copies in [
        ("val", val_df, 0),
        ("test", test_df, 0),
        ("train", train_df, args.augment_copies),
    ]:
        extract_split(
            encoder,
            split_df,
            split_name,
            augment_copies=copies,
            pooling=args.pooling,
            out_prefix=args.prefix,
        )
