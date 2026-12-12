"""Speaker embeddings ("voiceprints").

* ``ecapa`` (default): SpeechBrain ECAPA-TDNN trained on VoxCeleb1+2 (~7k speakers),
  192-D. Public model, no token needed. Same-speaker cosine is typically > 0.5 and
  different-speaker < 0.3, so a single threshold works for identification.
* ``mfcc`` (classical DSP baseline for the course comparison): 19 MFCCs (c0/energy
  dropped - it encodes loudness, not identity) + deltas, summarised by mean and std
  over the window. Fixes the old implementation, whose std half was constant.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Literal

import numpy as np

from minutesai.config import MODELS_DIR, SAMPLE_RATE

Backend = Literal["ecapa", "mfcc"]
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-9)


@lru_cache(maxsize=1)
def _ecapa():
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    # Apple-silicon GPU (MPS) is ~50-100x faster than CPU for ECAPA on a Mac.
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model = EncoderClassifier.from_hparams(
        source=ECAPA_SOURCE,
        savedir=str(MODELS_DIR / "spkrec-ecapa-voxceleb"),
        run_opts={"device": device},
    )
    model.eval()
    return model, device


def _ecapa_batch(windows: List[np.ndarray], batch_size: int = 64) -> np.ndarray:
    import torch

    model, device = _ecapa()
    out = []
    for i in range(0, len(windows), batch_size):
        batch = windows[i : i + batch_size]
        max_len = max(len(w) for w in batch)
        wav = np.zeros((len(batch), max_len), dtype=np.float32)
        lens = np.zeros(len(batch), dtype=np.float32)
        for j, w in enumerate(batch):
            wav[j, : len(w)] = w
            lens[j] = len(w) / max_len
        with torch.inference_mode():
            emb = model.encode_batch(torch.from_numpy(wav).to(device), torch.from_numpy(lens).to(device))
        out.append(emb.squeeze(1).cpu().numpy())
    return l2norm(np.concatenate(out, axis=0))


def _mfcc_one(w: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    w = np.append(w[0], w[1:] - 0.97 * w[:-1])  # pre-emphasis
    m = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=20, n_fft=512, hop_length=160, win_length=400, window="hamming")[1:]
    d = librosa.feature.delta(m, width=min(9, m.shape[1] - (1 - m.shape[1] % 2))) if m.shape[1] >= 3 else np.zeros_like(m)
    f = np.vstack([m, d])
    return np.concatenate([f.mean(axis=1), f.std(axis=1)])


def embed_windows(windows: List[np.ndarray], backend: Backend = "ecapa", sr: int = SAMPLE_RATE) -> np.ndarray:
    """Embed a list of waveforms -> (N, D) array. MFCC vectors are *not* normalised here;
    they need per-recording standardisation (see ``standardize``)."""
    if not windows:
        return np.zeros((0, 192 if backend == "ecapa" else 76), dtype=np.float32)
    windows = [w if len(w) >= 400 else np.pad(w, (0, 400 - len(w))) for w in windows]
    if backend == "ecapa":
        return _ecapa_batch(windows)
    if backend == "mfcc":
        return np.stack([_mfcc_one(w, sr) for w in windows]).astype(np.float32)
    raise ValueError(f"unknown backend {backend}")


def standardize(emb: np.ndarray, backend: Backend) -> np.ndarray:
    """Per-recording normalisation before clustering.

    MFCC statistics share a large common component (channel, language), so we z-score each
    dimension across the recording - the embedding-level analogue of CMVN. ECAPA vectors are
    already speaker-discriminative and only need L2 normalisation.
    """
    if backend == "mfcc" and len(emb) > 1:
        emb = (emb - emb.mean(0)) / (emb.std(0) + 1e-6)
    return l2norm(emb)


def embed_audio(audio: np.ndarray, backend: Backend = "ecapa", sr: int = SAMPLE_RATE, chunk_sec: float = 3.0) -> np.ndarray:
    """One voiceprint for a whole clip: average of chunk embeddings (robust to length)."""
    n = int(chunk_sec * sr)
    chunks = [audio[i : i + n] for i in range(0, max(1, len(audio) - n // 2), n)] or [audio]
    chunks = [c for c in chunks if len(c) >= sr // 2] or [audio]
    return l2norm(embed_windows(chunks, backend, sr).mean(axis=0))
