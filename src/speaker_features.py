"""
src/speaker_features.py — Speaker Feature & Embedding Extractors (MFCC Baseline + WavLM X-Vectors)
=================================================================================================

Functions Defined in This File:
- `l2_normalize(vec)`: Scales any 1D embedding vector to unit L2 norm.
- `cosine_similarity(a, b)`: Computes cosine similarity (`dot(a_norm, b_norm)`) between two speaker vectors.
- `extract_mfcc_embedding(audio, sr=16000, ...)`: Classical DSP baseline extracting MFCC + Delta + Delta-Delta statistics.
- `_load_wavlm_sv(model_id)`: Loads and caches Hugging Face's `microsoft/wavlm-base-plus-sv` model (`@lru_cache`).
- `extract_wavlm_embedding(audio, sr=16000, ...)`: Deep neural 512-D speaker X-Vector extractor.
- `extract_speaker_embedding(audio, sr=16000, method="wavlm")`: Unified dispatcher selecting `"wavlm"` or `"mfcc"`.

Key External Libraries Used:
- `librosa.feature.mfcc`, `librosa.feature.delta`, `torch`, `transformers` (`AutoFeatureExtractor`, `WavLMForXVector`), `numpy`.

Step-by-Step Execution Flow:
1. Classical Acoustic Baseline (`extract_mfcc_embedding`):
   - Pad very short clips (< 25 ms) and apply first-order pre-emphasis (`coeff=0.97`).
   - Extract 20 MFCCs using a 25 ms (`400` samples) Hamming window and 10 ms (`160` samples) hop (`n_fft=512`).
   - Compute 1st-order (`delta`) and 2nd-order (`delta2`) spectral dynamics and stack into a 60-channel feature matrix.
   - Apply utterance-level Cepstral Mean & Variance Normalization (CMVN) and pool mean + normalized std into a 120-D vector.
   - L2-normalize the final vector for cosine scoring.
2. Deep Speaker Embedding (`extract_wavlm_embedding`):
   - Pad clips shorter than 0.3 s so the Transformer receptive field has valid input.
   - Tokenize/normalize raw 16 kHz waveform via `AutoFeatureExtractor`.
   - Run a no-grad forward pass through `WavLMForXVector` to extract the 512-D speaker embedding.
   - L2-normalize the embedding so dot products equal cosine similarity.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from src.audio_utils import TARGET_SR, apply_preemphasis

EmbeddingMethod = Literal["wavlm", "mfcc"]
WAVLM_MODEL_ID = "microsoft/wavlm-base-plus-sv"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized 1D float32 vector."""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a_n = l2_normalize(a)
    b_n = l2_normalize(b)
    return float(np.dot(a_n, b_n))


def extract_mfcc_embedding(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    n_mfcc: int = 20,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
) -> np.ndarray:
    """Classical DSP speaker vector: Pre-emphasis -> MFCC + Delta + Delta2 -> CMVN -> Mean+Std.

    Returns an L2-normalized (6 * n_mfcc)-dimensional vector.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < win_length:
        audio = np.pad(audio, (0, win_length - audio.size))

    emphasized = apply_preemphasis(audio, coeff=0.97)
    import librosa

    mfcc = librosa.feature.mfcc(
        y=emphasized,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hamming",
    )
    delta = librosa.feature.delta(mfcc, width=min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else max(3, mfcc.shape[1] - 1)))
    delta2 = librosa.feature.delta(
        mfcc,
        order=2,
        width=min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else max(3, mfcc.shape[1] - 1)),
    )
    stacked = np.vstack([mfcc, delta, delta2])  # (3 * n_mfcc, T)

    # Utterance-level Cepstral Mean & Variance Normalization (per feature channel)
    mean = np.mean(stacked, axis=1, keepdims=True)
    std = np.std(stacked, axis=1, keepdims=True) + 1e-6
    normed = (stacked - mean) / std

    # Statistics pooling over unnormalized MFCC+deltas retains speaker channel profile
    # while CMVN stabilizes short-term variance; combine pooled raw mean + normalized std
    pooled = np.concatenate([np.mean(stacked, axis=1), np.std(normed, axis=1)])
    return l2_normalize(pooled)


@lru_cache(maxsize=1)
def _load_wavlm_sv(model_id: str = WAVLM_MODEL_ID) -> Tuple[object, object]:
    """Load and cache pretrained WavLM speaker verification model."""
    import torch  # noqa: F401 - ensure torch initializes before transformers submodules
    from transformers.models.auto.feature_extraction_auto import AutoFeatureExtractor
    from transformers.models.wavlm.modeling_wavlm import WavLMForXVector

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = WavLMForXVector.from_pretrained(model_id)
    model.eval()
    return feature_extractor, model


def extract_wavlm_embedding(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    model_id: str = WAVLM_MODEL_ID,
) -> np.ndarray:
    """Extract deep speaker x-vector embedding using WavLM-base-plus-sv."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    # WavLM expects at least ~0.25s of audio
    min_len = int(0.3 * sr)
    if audio.size < min_len:
        audio = np.pad(audio, (0, min_len - audio.size))

    feature_extractor, model = _load_wavlm_sv(model_id)
    import torch

    inputs = feature_extractor(
        audio,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.embeddings[0].cpu().numpy()
    return l2_normalize(emb)


def extract_speaker_embedding(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    method: EmbeddingMethod = "wavlm",
) -> np.ndarray:
    """Unified interface for extracting speaker embeddings."""
    if method == "mfcc":
        return extract_mfcc_embedding(audio, sr=sr)
    if method == "wavlm":
        return extract_wavlm_embedding(audio, sr=sr)
    raise ValueError(f"Unknown embedding method: {method}")
