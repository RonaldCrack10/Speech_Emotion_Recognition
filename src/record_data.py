"""Interactive helper script to record custom emotion samples for domain adaptation."""

from pathlib import Path

import numpy as np
import soundfile as sf

from data import labels, sample_rate
from live import record

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"

SPEAKER = ""  # Set per speaker, e.g. "anna"
REPS = 3      # Repetitions per emotion and sentence
SENTENCES = [
    "Kids are talking by the door",
    "Dogs are sitting by the door",
    "The car is in front of the house",
    "I have just receive the message",
]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for emo in labels:
        for s_idx, sentence in enumerate(SENTENCES):
            for rep in range(1, REPS + 1):
                path = OUT / f"own_{SPEAKER}_{emo}_s{s_idx}_{rep:02d}.wav"
                if path.exists():
                    continue
                while True:
                    input(f'\n[{emo.upper()}] "{sentence}"   Press Enter, then speak ')
                    y = record(4)
                    rms = float(np.sqrt((y ** 2).mean()))
                    if rms < 0.01:
                        print(f"Voice level too low (RMS {rms:.4f}), please repeat")
                        continue
                    if input("Save? Enter = yes, n = no ").strip().lower() != "n":
                        break
                sf.write(path, y, sample_rate)
                print("Saved:", path.name)


if __name__ == "__main__":
    run()
