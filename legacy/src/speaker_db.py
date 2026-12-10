"""
src/speaker_db.py — Scalable Multi-Speaker Enrollment Database & Open-Set Identification
======================================================================================

Functions & Classes Defined in This File:
- `IdentificationResult`: Dataclass storing predicted `speaker`, top `score`, `all_scores`, and `is_known` flag.
- `SpeakerDatabase`: Manages voiceprint enrollment, identification, saving, and loading for N speakers.
  - `enroll_waveform(...)`: Enrolls a speaker from an in-memory waveform using VAD + sliding-window centroid pooling.
  - `enroll_file(speaker_name, file_path, ...)`: Loads an audio/video file via `load_audio` and calls `enroll_waveform`.
  - `identify_embedding(embedding, threshold=0.25)`: Compares an embedding against all enrolled speakers via cosine similarity.
  - `identify_waveform(audio, sr=16000, threshold=0.25, ...)`: Runs VAD + embedding extraction + `identify_embedding`.
  - `save(directory)` / `load(directory, method)`: Persists voiceprints to `.npz` and metadata to `.json`.

Key Functions Imported:
- `load_audio`, `extract_voiced_audio` (`src.audio_utils`), `extract_speaker_embedding`, `cosine_similarity`, `l2_normalize` (`src.speaker_features`).

Step-by-Step Execution Flow:
1. Speaker Enrollment (`enroll_waveform`):
   - Strip silence with `extract_voiced_audio` so silence doesn't dilute the voiceprint.
   - Slice voiced speech into overlapping 3.0 s chunks (1.5 s hop) and extract one embedding per chunk.
   - Average and L2-normalize the chunk embeddings into a single centroid voiceprint stored under `speaker_name`.
   - Record duration and source file metadata (works identically for 2 speakers or N speakers).
2. Speaker Identification (`identify_embedding` / `identify_waveform`):
   - Extract an embedding from the query audio (after VAD trimming).
   - Compute cosine similarity against every enrolled centroid in `self.embeddings`.
   - Pick the highest-scoring speaker; if `best_score < threshold`, label as `"Unknown"` (open-set rejection).
3. Persistence (`save` / `load`):
   - Save all speaker arrays into `speaker_db_<method>.npz` and metadata into `speaker_db_<method>.json`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.audio_utils import TARGET_SR, detect_speech_segments, extract_voiced_audio, load_audio
from src.speaker_features import (
    EmbeddingMethod,
    cosine_similarity,
    extract_speaker_embedding,
    l2_normalize,
)


@dataclass
class IdentificationResult:
    """Result of matching an audio segment against enrolled speakers."""

    speaker: str
    score: float
    all_scores: Dict[str, float]
    is_known: bool


class SpeakerDatabase:
    """Stores enrolled speaker voiceprints for arbitrary number of speakers N >= 1."""

    def __init__(self, method: EmbeddingMethod = "wavlm") -> None:
        self.method: EmbeddingMethod = method
        self.embeddings: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, dict] = {}

    @property
    def speakers(self) -> List[str]:
        return sorted(self.embeddings.keys())

    def enroll_waveform(
        self,
        speaker_name: str,
        audio: np.ndarray,
        sr: int = TARGET_SR,
        source_file: str = "",
        use_vad: bool = True,
        chunk_sec: float = 3.0,
        hop_sec: float = 1.5,
    ) -> np.ndarray:
        """Enroll or update a speaker's voiceprint from a waveform.

        For longer enrollment clips, averages chunk-level normalized embeddings
        to produce a robust speaker centroid.
        """
        voiced = extract_voiced_audio(audio, sr=sr) if use_vad else audio
        if voiced.size < int(0.5 * sr):
            voiced = audio

        chunk_samples = int(chunk_sec * sr)
        hop_samples = int(hop_sec * sr)

        if len(voiced) <= chunk_samples:
            centroid = extract_speaker_embedding(voiced, sr=sr, method=self.method)
        else:
            chunk_embs = []
            for start in range(0, len(voiced) - int(1.0 * sr) + 1, hop_samples):
                end = min(len(voiced), start + chunk_samples)
                if end - start < int(1.0 * sr):
                    continue
                chunk_embs.append(
                    extract_speaker_embedding(voiced[start:end], sr=sr, method=self.method)
                )
                if end == len(voiced):
                    break
            if not chunk_embs:
                centroid = extract_speaker_embedding(voiced, sr=sr, method=self.method)
            else:
                centroid = l2_normalize(np.mean(np.stack(chunk_embs, axis=0), axis=0))

        self.embeddings[speaker_name] = centroid
        self.metadata[speaker_name] = {
            "method": self.method,
            "raw_duration_sec": round(len(audio) / sr, 3),
            "voiced_duration_sec": round(len(voiced) / sr, 3),
            "source_file": source_file,
        }
        return centroid

    def enroll_file(
        self,
        speaker_name: str,
        file_path: str | Path,
        use_vad: bool = True,
    ) -> np.ndarray:
        """Load an audio/video file and enroll the speaker."""
        audio, sr = load_audio(file_path, target_sr=TARGET_SR)
        return self.enroll_waveform(
            speaker_name=speaker_name,
            audio=audio,
            sr=sr,
            source_file=str(file_path),
            use_vad=use_vad,
        )

    def identify_embedding(
        self,
        embedding: np.ndarray,
        threshold: float = 0.25,
    ) -> IdentificationResult:
        """Match a speaker embedding against all enrolled voiceprints."""
        if not self.embeddings:
            return IdentificationResult(
                speaker="Unknown", score=0.0, all_scores={}, is_known=False
            )

        scores = {
            name: cosine_similarity(embedding, ref_emb)
            for name, ref_emb in self.embeddings.items()
        }
        best_speaker = max(scores, key=lambda k: scores[k])
        best_score = scores[best_speaker]
        is_known = best_score >= threshold
        return IdentificationResult(
            speaker=best_speaker if is_known else "Unknown",
            score=best_score,
            all_scores=scores,
            is_known=is_known,
        )

    def identify_waveform(
        self,
        audio: np.ndarray,
        sr: int = TARGET_SR,
        threshold: float = 0.25,
        use_vad: bool = True,
    ) -> IdentificationResult:
        """Identify the speaker of an arbitrary audio clip."""
        voiced = extract_voiced_audio(audio, sr=sr) if use_vad else audio
        if voiced.size < int(0.3 * sr):
            voiced = audio
        emb = extract_speaker_embedding(voiced, sr=sr, method=self.method)
        return self.identify_embedding(emb, threshold=threshold)

    def save(self, directory: str | Path) -> Path:
        """Persist speaker embeddings and metadata to disk."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"speaker_db_{self.method}.npz"
        meta_path = out_dir / f"speaker_db_{self.method}.json"

        np.savez(npz_path, **self.embeddings)
        payload = {"method": self.method, "speakers": self.metadata}
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, directory: str | Path, method: EmbeddingMethod = "wavlm") -> "SpeakerDatabase":
        """Load persisted speaker database from disk."""
        in_dir = Path(directory)
        npz_path = in_dir / f"speaker_db_{method}.npz"
        meta_path = in_dir / f"speaker_db_{method}.json"

        db = cls(method=method)
        if npz_path.exists():
            data = np.load(npz_path)
            for key in data.files:
                db.embeddings[key] = data[key].astype(np.float32)
        if meta_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            db.metadata = payload.get("speakers", {})
        return db
