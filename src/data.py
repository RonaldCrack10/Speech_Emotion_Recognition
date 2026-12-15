"""Dataset management, speaker-independent splitting, and shared audio preprocessing."""

from __future__ import annotations

from pathlib import Path
import random

import librosa
import numpy as np
import pandas as pd
import torch

# Resolve project root regardless of the current working directory
ROOT = Path(__file__).resolve().parents[1]


def _resolve_raw_dir(*candidates: Path) -> Path:
    """Return the first existing dataset directory, falling back to the primary layout."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


# Support both data/raw/ (README convention) and src/RawData/ (local layout)
ravdess_path = _resolve_raw_dir(
    ROOT / "data" / "raw" / "Ravedess dataset",
    ROOT / "data" / "raw" / "RAVDESS",
    ROOT / "src" / "RawData" / "Ravedess dataset",
)
tess_path = _resolve_raw_dir(
    ROOT / "data" / "raw" / "TESS Toronto emotional speech set data",
    ROOT / "data" / "raw" / "TESS",
    ROOT / "src" / "RawData" / "TESS Toronto emotional speech set data",
)
own_path = _resolve_raw_dir(
    ROOT / "data" / "raw",
    ROOT / "src" / "RawData",
)

sample_rate = 16_000  # WavLM requires 16 kHz audio
max_len = 4 * sample_rate  # Maximum clip length: 4 seconds = 64,000 samples
min_active_len = int(0.5 * sample_rate)  # Minimum length (0.5 s) for WavLM's CNN front-end

# RAVDESS filenames encode emotion in the 3rd field (02 = calm is skipped because TESS lacks it)
ravdess_map = {
    "01": "neutral",
    "02": None,
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# TESS filenames end with the emotion label ("ps" = pleasant surprise -> surprise)
tess_map = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "ps": "surprise",
}

labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
label_to_id = {label: idx for idx, label in enumerate(labels)}


def build_metadata(
    ravdess_dir: str | Path = ravdess_path,
    tess_dir: str | Path = tess_path,
    own_dir: str | Path | None = own_path,
) -> pd.DataFrame:
    """Scan RAVDESS, TESS, and optional custom recordings (own_*.wav) into a single metadata table."""
    rows: list[dict] = []

    ravdess_root = Path(ravdess_dir)
    if ravdess_root.exists():
        for p in sorted(ravdess_root.rglob("*.wav")):
            parts = p.stem.split("-")
            if len(parts) != 7:
                continue
            emo = ravdess_map.get(parts[2])
            if emo is None:
                continue
            rows.append(
                {
                    "path": str(p),
                    "label": label_to_id[emo],
                    "speaker": f"rav_{int(parts[6]):02d}",  # Speaker ID e.g. rav_01 .. rav_24
                    "corpus": "ravdess",
                }
            )

    tess_root = Path(tess_dir)
    if tess_root.exists():
        for p in sorted(tess_root.rglob("*.wav")):
            parts = p.stem.split("_")
            if len(parts) < 2:
                continue
            emo = tess_map.get(parts[-1].lower())
            if emo is None:
                continue
            rows.append(
                {
                    "path": str(p),
                    "label": label_to_id[emo],
                    "speaker": f"tess_{parts[0].lower()}",
                    "corpus": "tess",
                }
            )

    # Custom recordings from src/record_data.py (format: own_<speaker>_<emotion>_s<idx>_<rep>.wav)
    if own_dir is not None and Path(own_dir).exists():
        for p in sorted(Path(own_dir).glob("own_*.wav")):
            parts = p.stem.split("_")
            if len(parts) < 4:
                continue
            speaker_tag = parts[1].lower() or "anon"
            emo = parts[2].lower()
            if emo not in label_to_id:
                continue
            rows.append(
                {
                    "path": str(p),
                    "label": label_to_id[emo],
                    "speaker": f"own_{speaker_tag}",
                    "corpus": "own",
                }
            )

    return pd.DataFrame(rows, columns=["path", "label", "speaker", "corpus"])


def split(
    df: pd.DataFrame,
    val_actors: set[int] | None = None,
    test_actors: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split strictly by speaker so validation and test voices remain completely unseen."""
    if val_actors is None:
        val_actors = {15, 16, 17, 18, 19}
    if test_actors is None:
        test_actors = {20, 21, 22, 23, 24}

    val_ids = {f"rav_{int(a):02d}" for a in val_actors}
    test_ids = {f"rav_{int(b):02d}" for b in test_actors}

    val = df[df["speaker"].isin(val_ids)]
    test = df[df["speaker"].isin(test_ids)]
    train = df[~df["speaker"].isin(val_ids | test_ids)]

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def augment_data(y: np.ndarray) -> np.ndarray:
    """Simulate real microphone variations (gain, time shift, background noise) during training."""
    y = y.astype(np.float32, copy=True)
    if len(y) == 0:
        return y

    # Random gain scaling to mimic varying microphone distance
    if random.random() < 0.5:
        y = y * random.uniform(0.65, 1.35)

    # Small circular time shift within the window
    if random.random() < 0.5 and len(y) > 1600:
        shift = random.randint(-int(0.15 * sample_rate), int(0.15 * sample_rate))
        y = np.roll(y, shift)

    # Mild additive noise to reduce overfitting to clean studio recordings
    if random.random() < 0.6:
        noise_scale = max(float(y.std()) * random.uniform(0.005, 0.06), 1e-4)
        y = y + np.random.randn(len(y)).astype(np.float32) * noise_scale

    return y


def to_mono_float32(y: np.ndarray, sr: int = sample_rate) -> np.ndarray:
    """Convert arbitrary audio (stereo, int16/32, other sample rates) to 16 kHz mono float32."""
    arr = np.asarray(y)
    if arr.ndim > 1:
        # Handle both (samples, channels) and (channels, samples) layouts
        channel_axis = 0 if arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0] else -1
        arr = arr.mean(axis=channel_axis)

    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / max_val
    else:
        arr = arr.astype(np.float32)

    if sr != sample_rate and len(arr) > 0:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=sample_rate).astype(np.float32)
    return arr


def trim_silence_vad(mono: np.ndarray, sr: int = sample_rate, pad_ms: int = 100) -> np.ndarray: # Voice Activity Detection: Makes difference between Background noise and human voice.
    """Trim silence and room noise using an adaptive noise-floor threshold.

    Why instead of plain librosa.effects.trim?
    A single microphone click at the start/end skews librosa's peak reference,
    leaving silent pauses intact and pulling WavLM's mean-pooling toward 'sad'.
    """
    if len(mono) < int(0.2 * sr):
        return mono

    frame_len = int(0.025 * sr)  # 25 ms analysis window
    hop_len = int(0.010 * sr)    # 10 ms hop size
    rms = librosa.feature.rms(y=mono, frame_length=frame_len, hop_length=hop_len)[0]
    if len(rms) < 3 or float(rms.max()) <= 1e-8:
        return mono

    # 15th percentile estimates the noise floor; 98th percentile ignores brief click spikes
    noise_floor = float(np.percentile(rms, 15))
    speech_peak = float(np.percentile(rms, 98))
    thresh = max(noise_floor * 2.5, speech_peak * 0.08)

    active = np.flatnonzero(rms > thresh)
    if len(active) < 5:
        trimmed, _ = librosa.effects.trim(y=mono, top_db=25)
        return trimmed if len(trimmed) > 0 else mono

    pad_frames = max(1, int((pad_ms / 1000.0) * sr / hop_len))
    start_frame = max(0, int(active[0]) - pad_frames)
    end_frame = min(len(rms), int(active[-1]) + pad_frames + 1)

    start_sample = max(0, start_frame * hop_len)
    end_sample = min(len(mono), end_frame * hop_len + frame_len)
    trimmed = mono[start_sample:end_sample]
    return trimmed if len(trimmed) >= min_active_len // 2 else mono


def preprocess_audio(
    y: np.ndarray,
    sr: int = sample_rate,
    target_len: int = max_len,
    augment: bool = False,
    pad_to_target: bool = True,
) -> np.ndarray:
    """Prepare audio identically for training and live inference.

    For single-clip live inference, `pad_to_target=False` avoids appending empty zero-padded
    frames that would dilute WavLM's temporal pooling toward low-arousal emotions ('sad').
    """
    mono = trim_silence_vad(to_mono_float32(y, sr=sr), sr=sample_rate)

    if augment:
        mono = augment_data(mono)

    if len(mono) > target_len:
        if augment:
            start = random.randint(0, len(mono) - target_len)
        else:
            start = (len(mono) - target_len) // 2  # Center crop for evaluation/inference
        mono = mono[start : start + target_len]

    if pad_to_target and len(mono) < target_len:
        mono = np.pad(mono, (0, target_len - len(mono)))
    elif not pad_to_target and len(mono) < min_active_len:
        # Only pad up to 0.5 s if the spoken segment is extremely short
        mono = np.pad(mono, (0, min_active_len - len(mono)))

    # Per-clip z-score normalization makes predictions invariant to absolute mic volume
    std = float(mono.std())
    return ((mono - float(mono.mean())) / (std + 1e-7)).astype(np.float32)


def class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute inverse class frequencies for balanced cross-entropy loss."""
    counts = np.bincount(df["label"], minlength=len(labels))
    weights = counts.sum() / (len(labels) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


class EmotionDataset:
    """PyTorch dataset yielding (normalized_waveform, emotion_id)."""

    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.df = df
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        y, _ = librosa.load(path=row["path"], sr=sample_rate, mono=True)
        processed = preprocess_audio(y, sr=sample_rate, augment=self.augment, pad_to_target=True)
        return torch.tensor(processed, dtype=torch.float32), int(row["label"])


if __name__ == "__main__":
    df = build_metadata(ravdess_dir=ravdess_path, tess_dir=tess_path)
    train_df, val_df, test_df = split(df=df)
    print(f"Total: {len(df)} | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("Corpora:", df["corpus"].value_counts().to_dict())
