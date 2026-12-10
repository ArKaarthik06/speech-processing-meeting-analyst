"""
src/audio_utils.py — Audio Decoding, DSP Preprocessing, and Voice Activity Detection (VAD)
==========================================================================================

Functions & Classes Defined in This File:
- `SpeechSegment`: Dataclass holding a voiced interval (`start_sec`, `end_sec`, `start_sample`, `end_sample`, `duration`).
- `load_audio(path, target_sr=16000)`: Decodes `.wav`, `.mp4`, `.m4a`, `.mp3`, `.flac`, `.ogg` into mono float32 at 16 kHz.
- `_resample_linear_or_soxr(audio, orig_sr, target_sr)`: Resamples waveforms using `librosa.resample` (or `scipy.signal.resample_poly`).
- `save_wav(path, audio, sr=16000)`: Saves a mono float32 array as a 16-bit PCM `.wav` file via `soundfile.write`.
- `preprocess_waveform(audio, peak_target=0.95)`: Removes DC offset and peak-normalizes amplitude.
- `apply_preemphasis(audio, coeff=0.97)`: Applies a 1st-order high-pass pre-emphasis filter.
- `detect_speech_segments(...)`: Energy + Zero-Crossing Rate (ZCR) Voice Activity Detector.
- `extract_voiced_audio(audio, sr=16000, segments=None)`: Concatenates only voiced speech intervals.

Key External Libraries Used:
- `av` (PyAV / bundled FFmpeg), `soundfile`, `librosa`, `scipy.signal`, `numpy`.

Step-by-Step Execution Flow:
1. Decoding (`load_audio`):
   - If the file is `.wav`/`.flac`/`.ogg`, read directly via `soundfile` and mix stereo channels to mono.
   - If the file is `.mp4`/`.m4a`/`.mp3`, open with `av.open`, extract the audio stream, and resample frames to 16 kHz mono float32.
2. Waveform Conditioning (`preprocess_waveform`):
   - Subtract the mean (DC offset removal) and scale so peak amplitude equals 0.95.
3. Pre-emphasis (`apply_preemphasis`, used before MFCC extraction):
   - Compute `y[n] = x[n] - 0.97 * x[n-1]` to boost high-frequency formants.
4. Voice Activity Detection (`detect_speech_segments`):
   - Slice the signal into overlapping 25 ms Hamming-windowed frames (10 ms hop).
   - Compute RMS energy and Zero-Crossing Rate (ZCR) per frame.
   - Estimate ambient noise floor (25th percentile of RMS) and compute an adaptive speech threshold.
   - Mark frames as voiced when `rms >= threshold` and `zcr <= 0.45` (suppresses sharp non-speech clicks).
   - Apply hangover padding (200 ms), merge gaps shorter than 300 ms, and discard blips shorter than 250 ms.
5. Voiced Extraction (`extract_voiced_audio`):
   - Slice and concatenate all `SpeechSegment` intervals into a single clean speech-only waveform.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import av
import numpy as np
import soundfile as sf

TARGET_SR = 16000


@dataclass
class SpeechSegment:
    """Represents a voiced time interval in seconds and sample indices."""

    start_sec: float
    end_sec: float
    start_sample: int
    end_sample: int

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> Tuple[np.ndarray, int]:
    """Decode any audio/video file (.wav, .mp4, .m4a, .mp3) to mono float32 at target_sr."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    if file_path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        audio, sr = sf.read(str(file_path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            audio = _resample_linear_or_soxr(audio, sr, target_sr)
        return preprocess_waveform(audio), target_sr

    # Use PyAV (bundled FFmpeg) so .mp4/.m4a/.mp3 work without system ffmpeg on PATH
    chunks: List[np.ndarray] = []
    with av.open(str(file_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {file_path}")
        stream = audio_streams[0]
        resampler = av.AudioResampler(
            format="flt",
            layout="mono",
            rate=target_sr,
        )
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
            chunks.append(arr)

    if not chunks:
        raise ValueError(f"Decoded 0 audio samples from {file_path}")

    audio = np.concatenate(chunks).astype(np.float32)
    return preprocess_waveform(audio), target_sr


def _resample_linear_or_soxr(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio cleanly."""
    if orig_sr == target_sr:
        return audio
    try:
        import librosa

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except Exception:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(orig_sr, target_sr)
        return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)


def save_wav(path: str | Path, audio: np.ndarray, sr: int = TARGET_SR) -> Path:
    """Save mono float32 waveform to a PCM16 WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    sf.write(str(out_path), clipped, sr, subtype="PCM_16")
    return out_path


def preprocess_waveform(audio: np.ndarray, peak_target: float = 0.95) -> np.ndarray:
    """Remove DC offset and peak-normalize waveform."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return audio
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio * (peak_target / peak)
    return audio


def apply_preemphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply first-order high-pass pre-emphasis filter: y[n] = x[n] - coeff * x[n-1]."""
    if audio.size < 2:
        return audio.copy()
    return np.append(audio[0], audio[1:] - coeff * audio[:-1]).astype(np.float32)


def detect_speech_segments(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    energy_percentile: float = 25.0,
    min_energy_ratio: float = 0.04,
    hangover_ms: float = 100.0,
    min_speech_ms: float = 250.0,
    merge_gap_ms: float = 200.0,
) -> List[SpeechSegment]:
    """Short-time energy + Zero-Crossing Rate Voice Activity Detection (VAD).

    Uses adaptive noise-floor estimation combined with RMS energy thresholding,
    hangover padding, and gap merging.
    """
    n_samples = len(audio)
    if n_samples == 0:
        return []

    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))

    if n_samples < frame_len:
        return [SpeechSegment(0.0, n_samples / sr, 0, n_samples)]

    n_frames = 1 + (n_samples - frame_len) // hop_len
    window = np.hamming(frame_len).astype(np.float32)

    rms = np.zeros(n_frames, dtype=np.float32)
    zcr = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        start = i * hop_len
        frame = audio[start : start + frame_len] * window
        rms[i] = float(np.sqrt(np.mean(frame ** 2) + 1e-12))
        signs = np.signbit(frame)
        zcr[i] = float(np.mean(signs[1:] != signs[:-1]))

    noise_floor = float(np.percentile(rms, energy_percentile))
    peak_rms = float(np.max(rms))
    # Threshold sits safely above ambient noise floor while catching quiet speech
    energy_thresh = max(noise_floor * 2.2, peak_rms * min_energy_ratio, 1e-4)

    # Voiced speech typically has strong energy and bounded ZCR (filters sharp clicks)
    voiced = (rms >= energy_thresh) & (zcr <= 0.45)

    # Apply hangover padding around voiced frames
    hangover_frames = max(1, int(round(hangover_ms / hop_ms)))
    padded = voiced.copy()
    for idx in np.where(voiced)[0]:
        lo = max(0, idx - hangover_frames // 2)
        hi = min(n_frames, idx + hangover_frames + 1)
        padded[lo:hi] = True

    # Convert boolean frame mask to sample intervals
    raw_segments: List[Tuple[int, int]] = []
    in_seg = False
    seg_start_frame = 0
    for i, flag in enumerate(padded):
        if flag and not in_seg:
            in_seg = True
            seg_start_frame = i
        elif not flag and in_seg:
            in_seg = False
            s = seg_start_frame * hop_len
            e = min(n_samples, (i - 1) * hop_len + frame_len)
            raw_segments.append((s, e))
    if in_seg:
        s = seg_start_frame * hop_len
        raw_segments.append((s, n_samples))

    if not raw_segments:
        return []

    # Merge segments separated by brief pauses (< merge_gap_ms)
    merge_gap_samples = int(sr * merge_gap_ms / 1000.0)
    merged: List[List[int]] = [[raw_segments[0][0], raw_segments[0][1]]]
    for s, e in raw_segments[1:]:
        if s - merged[-1][1] <= merge_gap_samples:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    # Filter very short blips (< min_speech_ms)
    min_speech_samples = int(sr * min_speech_ms / 1000.0)
    segments = [
        SpeechSegment(
            start_sec=s / sr,
            end_sec=e / sr,
            start_sample=s,
            end_sample=e,
        )
        for s, e in merged
        if (e - s) >= min_speech_samples
    ]
    return segments


def extract_voiced_audio(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    segments: List[SpeechSegment] | None = None,
) -> np.ndarray:
    """Concatenate only the voiced segments of a waveform."""
    if segments is None:
        segments = detect_speech_segments(audio, sr=sr)
    if not segments:
        return audio.copy()
    return np.concatenate([audio[seg.start_sample : seg.end_sample] for seg in segments]).astype(
        np.float32
    )
