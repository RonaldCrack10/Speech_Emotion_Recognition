"""extract.py: Compute frozen WavLM-Large embeddings once and save them as .npz files.

Supports both standard mean pooling ('mean', 1024-dim, compatible with existing checkpoints)
and masked mean+std statistics pooling ('stats', 2048-dim) to preserve energy/pitch spikes
for high-arousal emotions such as 'fear', 'happy', and 'surprise'.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import WavLMModel

from data import EmotionDataset, build_metadata, ravdess_path, split, tess_path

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
    """Convert normalized waveform batches (B, L) into layer embeddings (B, 25, D)."""
    kwargs = {"output_hidden_states": True}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    out = encoder(x, **kwargs)
    h = torch.stack(out.hidden_states, dim=1)  # (B, 25, T, 1024) for WavLM-Large

    if attention_mask is not None and hasattr(encoder, "_get_feature_vector_attention_mask"):
        # Pool only over active speech frames so zero-padding does not dilute embeddings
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
    """Extract embeddings for one split, optionally adding augmented training copies."""
    # Always run one clean pass first; additional passes apply mic/noise augmentation
    passes = [("clean", False)] + [(f"aug_{i + 1}", True) for i in range(augment_copies)]
    feats, ys, speakers, corpora = [], [], [], []

    for tag, aug in passes:
        # shuffle=False is required so embedding indices stay aligned with dataframe rows
        loader = DataLoader(EmotionDataset(df, augment=aug), batch_size=batch_size, shuffle=False)
        for x, _ in tqdm(loader, desc=f"{name} ({tag})"):
            # Derive an active-sample mask when clips are zero-padded at the tail
            mask = (x.abs() > 1e-6).long().to(device)
            # Keep at least the first frame active in case a clip is completely silent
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
    print(f"Saved: {out_file.name} -> {X.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract WavLM-Large embeddings")
    parser.add_argument("--augment-copies", type=int, default=2, help="Extra augmented passes for train")
    parser.add_argument("--pooling", choices=["mean", "stats"], default="mean", help="mean (1024) or stats (2048)")
    parser.add_argument("--prefix", default="emb", help="Filename prefix under data/processed/")
    args = parser.parse_args()

    encoder = WavLMModel.from_pretrained("microsoft/wavlm-large").to(device).eval()
    df = build_metadata(ravdess_path, tess_path)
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
