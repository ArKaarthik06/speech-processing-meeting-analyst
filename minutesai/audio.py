"""Audio decoding + Voice Activity Detection.

* ``load_audio`` decodes any container (wav/mp3/m4a/mp4/webm/ogg/flac...) to 16 kHz mono
  float32 with PyAV (bundled FFmpeg, no system install needed).
* ``speech_regions`` uses the Silero neural VAD that ships with faster-whisper. Unlike a
  plain energy threshold it is trained to reject non-speech noise (fans, typing, a
  stray open mic with traffic), which is what made the old energy VAD label noise as
  speech.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import av
import numpy as np
import soundfile as sf

from minutesai.config import SAMPLE_RATE


@dataclass
class Region:
    start: float  # seconds
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    chunks: List[np.ndarray] = []
    with av.open(str(path)) as container:
        streams = [s for s in container.streams if s.type == "audio"]
        if not streams:
            raise ValueError(f"No audio stream in {path.name}")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in container.decode(streams[0]):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError(f"Decoded no audio from {path.name}")
    audio = np.concatenate(chunks).astype(np.float32)
    audio -= float(audio.mean())
    peak = float(np.abs(audio).max())
    if peak > 1e-6:
        audio *= 0.95 / peak
    return audio


def save_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(audio, -1, 1), sr, subtype="PCM_16")
    return path


def speech_regions(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    threshold: float = 0.25,  # tuned on AMI dev: 0.5 -> 0.25 cut missed speech 17.7% -> 13.5%
    min_speech_ms: int = 250,
    min_silence_ms: int = 300,
    pad_ms: int = 100,
) -> List[Region]:
    """Silero neural VAD -> list of speech regions (seconds)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opts = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=pad_ms,
    )
    ts = get_speech_timestamps(audio, vad_options=opts, sampling_rate=sr)
    return [Region(t["start"] / sr, t["end"] / sr) for t in ts]


def energy_regions(audio: np.ndarray, sr: int = SAMPLE_RATE, frame_ms: int = 30) -> List[Region]:
    """Classical short-time-energy VAD (kept as a DSP baseline for comparison)."""
    hop = int(sr * frame_ms / 1000)
    n = len(audio) // hop
    if n == 0:
        return []
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    noise, peak = np.percentile(db, 10), np.percentile(db, 99)
    voiced = db > noise + max(6.0, 0.3 * (peak - noise))
    regions, start = [], None
    for i, v in enumerate(np.append(voiced, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append(Region(start * hop / sr, i * hop / sr))
            start = None
    merged: List[Region] = []
    for r in regions:
        if merged and r.start - merged[-1].end < 0.3:
            merged[-1].end = r.end
        else:
            merged.append(r)
    return [r for r in merged if r.duration >= 0.25]
