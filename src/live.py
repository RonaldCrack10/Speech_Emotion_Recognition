"""live.py: Echtzeit-Inferenz, Mikrofonaufnahme und Sliding-Window-Timeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import WavLMModel

from data import labels as default_labels
from data import (
    max_len,
    min_active_len,
    preprocess_audio,
    sample_rate,
    to_mono_float32,
    trim_silence_vad,
)
from extract import extract_batch
from training import CKPT, ROOT, load_checkpoint

device = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_METRICS_PATH = ROOT / "results" / "test_metrics.json"


def _default_temperature() -> float:
    """Liest die auf dem Validierungsset kalibrierte Temperatur aus results/test_metrics.json."""
    if DEFAULT_METRICS_PATH.exists():
        try:
            data = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
            temp = float(data.get("temperature", 1.0))
            if 0.2 <= temp <= 10.0:
                return temp
        except (ValueError, OSError):
            pass
    return 1.0


def compute_rms(y: np.ndarray, sr: int = sample_rate) -> float:
    """Berechnet den RMS-Lautstärkepegel des auf 16 kHz Mono konvertierten Signals."""
    mono = to_mono_float32(y, sr=sr)
    if len(mono) == 0:
        return 0.0
    return float(np.sqrt(np.mean(mono**2)))


def preprocess(y: np.ndarray, sr: int = sample_rate, pad_to_target: bool = False) -> np.ndarray:
    """Bereitet Live-Audio auf.

    Standardmäßig wird `pad_to_target=False` genutzt: Bei kurzen Live-Äußerungen (z. B. 1,5 s)
    bleiben keine 2,5 s Zero-Padding im Input, die beim Pooling Richtung 'sad' ziehen würden.
    """
    return preprocess_audio(
        y,
        sr=sr,
        target_len=max_len,
        augment=False,
        pad_to_target=pad_to_target,
    )


def record(second: float = 4.0) -> np.ndarray:
    """Nimmt Mono-Audio mit 16 kHz über das Standard-Mikrofon auf."""
    import sounddevice as sd

    audio = sd.rec(
        int(second * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio[:, 0]


def show(audio: dict[str, float]) -> None:
    """Gibt sortierte Emotionswahrscheinlichkeiten übersichtlich im Terminal aus."""
    for k, v in sorted(audio.items(), key=lambda kv: -kv[1]):
        print(f"{k:9s} {'.' * int(v * 30):30s} {v:.2f}")


class Prediction:
    """Kapselt gefrorenes WavLM-Large + trainierten WeightedSER-Kopf für Live-Vorhersagen."""

    def __init__(
        self,
        ckpt_path: str | Path = CKPT,
        encoder: torch.nn.Module | None = None,
        device_name: str = device,
    ):
        self.device = device_name
        self.encoder = (
            encoder.to(self.device).eval()
            if encoder is not None
            else WavLMModel.from_pretrained("microsoft/wavlm-large").to(self.device).eval()
        )
        self.head, ckpt = load_checkpoint(ckpt_path=ckpt_path, map_location=self.device)
        self.mean = torch.from_numpy(ckpt["mean"]).to(self.device)
        self.std = torch.from_numpy(ckpt["std"]).to(self.device)
        self.labels = list(ckpt.get("labels", default_labels))
        # Erkennt automatisch ob der Checkpoint mit mean (1024) oder stats (2048) trainiert wurde
        self.pooling = "stats" if self.mean.shape[-1] == 2048 else "mean"
        self.temperature = float(ckpt.get("temperature", _default_temperature()))

    def layer_weights(self) -> np.ndarray:
        """Gibt die gelernten Softmax-Gewichte aller 25 WavLM-Schichten zurück."""
        return self.head.layer_weights().detach().cpu().numpy()

    @torch.no_grad()
    def _logits_from_waveforms(self, batch: torch.Tensor) -> torch.Tensor:
        emb = extract_batch(self.encoder, batch.to(self.device), pooling=self.pooling)
        emb = (emb - self.mean) / self.std
        return self.head(emb)

    @torch.no_grad()
    def predict(
        self,
        y: np.ndarray,
        sr: int = sample_rate,
        temperature: float | None = None,
    ) -> dict[str, float]:
        """Schätzt die Emotionsverteilung für einen einzelnen Sprach-Clip (ohne Null-Padding-Verwässerung)."""
        temp = self.temperature if temperature is None else float(temperature)
        x = torch.from_numpy(preprocess(y, sr=sr, pad_to_target=False)).float().unsqueeze(0)
        logits = self._logits_from_waveforms(x) / max(temp, 1e-4)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probs)}

    @torch.no_grad()
    def predict_timeline(
        self,
        y: np.ndarray,
        sr: int = sample_rate,
        window_s: float = 2.0,
        hop_s: float = 0.5,
        ema_alpha: float = 0.65,
        temperature: float | None = None,
    ) -> list[dict]:
        """Berechnet einen geglätteten Emotionsverlauf über überlappende Zeitfenster."""
        mono = to_mono_float32(y, sr=sr)
        if len(mono) == 0:
            return []

        signal = trim_silence_vad(mono, sr=sample_rate)
        if len(signal) < min_active_len:
            signal = mono

        win_samples = max(int(window_s * sample_rate), min_active_len)
        hop_samples = max(int(hop_s * sample_rate), int(0.25 * sample_rate))

        # Kurze Clips werden direkt als ein Punkt ausgewertet
        if len(signal) <= win_samples:
            probs = self.predict(signal, sr=sample_rate, temperature=temperature)
            return [{"t": round(len(signal) / sample_rate / 2, 2), "probs": probs}]

        windows = []
        times = []
        for start in range(0, len(signal) - win_samples + 1, hop_samples):
            chunk = signal[start : start + win_samples]
            # Stille Zwischenpausen überspringen, damit sie die Kurve nicht nach unten ziehen
            if float(np.sqrt(np.mean(chunk**2))) < 0.002:
                continue
            chunk_norm = (chunk - float(chunk.mean())) / (float(chunk.std()) + 1e-7)
            windows.append(chunk_norm.astype(np.float32))
            times.append(round((start + win_samples / 2) / sample_rate, 2))

        if not windows:
            probs = self.predict(signal, sr=sample_rate, temperature=temperature)
            return [{"t": round(len(signal) / sample_rate / 2, 2), "probs": probs}]

        # Alle Fenster in einem gemeinsamen Batch durch WavLM schicken (deutlich schneller auf CPU)
        temp = self.temperature if temperature is None else float(temperature)
        batch = torch.from_numpy(np.stack(windows)).float()
        logits = self._logits_from_waveforms(batch) / max(temp, 1e-4)
        raw_probs = torch.softmax(logits, dim=1).cpu().numpy()

        # Exponentielle Glättung (EMA) verhindert nervöses Springen zwischen benachbarten Fenstern
        timeline = []
        smoothed = raw_probs[0].copy()
        for idx, t in enumerate(times):
            if idx > 0:
                smoothed = ema_alpha * raw_probs[idx] + (1.0 - ema_alpha) * smoothed
            probs_dict = {label: float(p) for label, p in zip(self.labels, smoothed)}
            timeline.append({"t": t, "probs": probs_dict})
        return timeline


if __name__ == "__main__":
    pred = Prediction()
    while True:
        input("\nEnter drücken und 4s sprechen (Strg+C zum Beenden) ")
        y = record()
        print(f"Pegel (RMS): {compute_rms(y):.4f}")
        show(pred.predict(y))
        response = input("Noch einmal testen? (y/n): ").strip().lower()
        if response != "y":
            break
