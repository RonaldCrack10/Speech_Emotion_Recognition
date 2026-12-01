"""Dataset-Verwaltung, sprecherunabhängiger Split und gemeinsame Audio-Vorverarbeitung."""

from __future__ import annotations

from pathlib import Path
import random

import librosa
import numpy as np
import pandas as pd
import torch

# Projektwurzel unabhängig vom aktuellen Arbeitsverzeichnis bestimmen
ROOT = Path(__file__).resolve().parents[1]


def _resolve_raw_dir(*candidates: Path) -> Path:
    """Gibt den ersten existierenden Datensatz-Ordner zurück (Fallback auf Standardpfad)."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


# Unterstützt sowohl data/raw/ (Dokumentation) als auch src/RawData/ (lokales Setup)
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

sample_rate = 16_000  # WavLM erwartet zwingend 16 kHz Audio
max_len = 4 * sample_rate  # Maximale Cliplänge: 4 Sekunden = 64.000 Samples
min_active_len = int(0.5 * sample_rate)  # Mindestlänge (0,5 s) für das CNN-Frontend von WavLM

# RAVDESS-Dateinamen kodieren die Emotion im 3. Feld (02 = calm wird ausgelassen, da in TESS nicht vorhanden)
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

# TESS-Dateinamen enden auf den Emotionsnamen ("ps" = pleasant surprise -> surprise)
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
    """Liest RAVDESS, TESS und optionale eigene Mikrofon-Aufnahmen (own_*.wav) in eine Tabelle ein."""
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
                    "speaker": f"rav_{int(parts[6]):02d}",  # Sprecher-ID z. B. rav_01 .. rav_24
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

    # Eigene Aufnahmen aus src/record_data.py (Format: own_<sprecher>_<emotion>_s<idx>_<rep>.wav)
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
    """Teilt strikt nach Sprechern auf, sodass Validierungs- und Test-Stimmen völlig unbekannt bleiben."""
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
    """Simuliert reale Mikrofon-Variationen (Lautstärke, Zeitversatz, Hintergrundrauschen) für Training."""
    y = y.astype(np.float32, copy=True)
    if len(y) == 0:
        return y

    # Zufällige Verstärkung / Abschwächung (Mikrofonabstand)
    if random.random() < 0.5:
        y = y * random.uniform(0.65, 1.35)

    # Leichte Zeitverschiebung innerhalb des Fensters
    if random.random() < 0.5 and len(y) > 1600:
        shift = random.randint(-int(0.15 * sample_rate), int(0.15 * sample_rate))
        y = np.roll(y, shift)

    # Leichtes Hintergrundrauschen gegen Overfitting auf saubere Studioaufnahmen
    if random.random() < 0.6:
        noise_scale = max(float(y.std()) * random.uniform(0.005, 0.06), 1e-4)
        y = y + np.random.randn(len(y)).astype(np.float32) * noise_scale

    return y


def to_mono_float32(y: np.ndarray, sr: int = sample_rate) -> np.ndarray:
    """Konvertiert beliebiges Audio (Stereo, Int16/32, andere Abtastrate) sauber nach 16 kHz Mono float32."""
    arr = np.asarray(y)
    if arr.ndim > 1:
        # Unterstützt sowohl (Samples, Kanäle) als auch (Kanäle, Samples)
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


def trim_silence_vad(mono: np.ndarray, sr: int = sample_rate, pad_ms: int = 100) -> np.ndarray:
    """Schneidet Stille & Raumrauschen anhand des adaptiven Noise-Floors ab.

    Warum statt einfachem librosa.effects.trim?
    Ein einzelner Mikrofon-Klick am Anfang/Ende verzerrt den Peak-Referenzwert von librosa.trim,
    wodurch stille Pausen erhalten bleiben und WavLM beim Mean-Pooling Richtung 'sad' kippt.
    """
    if len(mono) < int(0.2 * sr):
        return mono

    frame_len = int(0.025 * sr)  # 25 ms Analysefenster
    hop_len = int(0.010 * sr)    # 10 ms Schrittweite
    rms = librosa.feature.rms(y=mono, frame_length=frame_len, hop_length=hop_len)[0]
    if len(rms) < 3 or float(rms.max()) <= 1e-8:
        return mono

    # 15. Perzentil schätzt den Grundrauschpegel; 98. Perzentil ignoriert kurze Klick-Spitzen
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
    """Bereitet Audio für Training und Live-Inferenz identisch auf.

    Bei Live-Einzelclips kann `pad_to_target=False` genutzt werden, damit leere Zero-Padding-Frames
    das zeitliche Mean-Pooling in WavLM nicht künstlich Richtung ruhiger Emotionen ('sad') verzerren.
    """
    mono = trim_silence_vad(to_mono_float32(y, sr=sr), sr=sample_rate)

    if augment:
        mono = augment_data(mono)

    if len(mono) > target_len:
        if augment:
            start = random.randint(0, len(mono) - target_len)
        else:
            start = (len(mono) - target_len) // 2  # Zentrierter Ausschnitt bei Evaluation/Inferenz
        mono = mono[start : start + target_len]

    if pad_to_target and len(mono) < target_len:
        mono = np.pad(mono, (0, target_len - len(mono)))
    elif not pad_to_target and len(mono) < min_active_len:
        # Nur auf 0,5 s auffüllen, falls der gesprochene Abschnitt extrem kurz war
        mono = np.pad(mono, (0, min_active_len - len(mono)))

    # Z-Score-Normierung pro Clip: macht das Modell unabhängig von absoluter Mikrofon-Lautstärke
    std = float(mono.std())
    return ((mono - float(mono.mean())) / (std + 1e-7)).astype(np.float32)


def class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Berechnet inverse Klassenhäufigkeiten für balancierte Cross-Entropy-Verluste."""
    counts = np.bincount(df["label"], minlength=len(labels))
    weights = counts.sum() / (len(labels) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


class EmotionDataset:
    """PyTorch-Dataset, das (normierte_Wellenform, Emotions_ID) liefert."""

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
