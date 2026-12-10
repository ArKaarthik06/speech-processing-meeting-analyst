"""Speaker diarization: *who spoke when*, with anonymous labels (SPEAKER_00, SPEAKER_01...).

No prior knowledge of anyone's voice is needed - voices are grouped purely by similarity
*within* the meeting. Naming the groups is a separate step (see ``speakers.py``).

Default backend (``ecapa``):
  1. Silero VAD -> speech regions.
  2. 1.5 s windows every 0.75 s inside each region -> ECAPA embedding per window.
  3. Spectral clustering with automatic speaker counting (NME-SC, Park et al. 2019): the
     affinity matrix is pruned to each window's top-p neighbours, p is auto-tuned, and the
     number of speakers is read off the largest eigengap of the graph Laplacian. A fixed k
     can be supplied when the organiser knows how many people attended.
  4. Two rounds of centroid re-assignment (k-means style refinement).
  5. Junk-cluster removal: a "speaker" with very little total speech (e.g. an unmuted mic
     picking up a noise burst, a cough) is folded into the nearest real speaker.
  6. Frame-level labelling + median smoothing -> contiguous segments.

Optional backend (``pyannote``): pyannote/speaker-diarization-3.1, overlap-aware.
Requires `pip install pyannote.audio`, HF_TOKEN in .env, and accepting the model terms at
https://hf.co/pyannote/speaker-diarization-3.1.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import median_filter
from scipy.linalg import eigh
from sklearn.cluster import KMeans

from minutesai.audio import Region, speech_regions
from minutesai.config import SAMPLE_RATE
from minutesai.embeddings import Backend, embed_windows, l2norm, standardize

FRAME = 0.02  # 20 ms label resolution
MAX_CLUSTER_POINTS = 3000  # longer meetings: cluster a uniform subsample, assign the rest


@dataclass
class Segment:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Diarization:
    segments: List[Segment]
    # Mean L2-normalised ECAPA embedding per speaker - used to match against enrolled people.
    centroids: Dict[str, np.ndarray] = field(default_factory=dict)
    regions: List[Region] = field(default_factory=list)

    @property
    def speakers(self) -> List[str]:
        return sorted({s.speaker for s in self.segments})

    def speaking_time(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.segments:
            out[s.speaker] = out.get(s.speaker, 0.0) + s.duration
        return out


def _windows(regions: List[Region], win: float, hop: float, min_len: float = 0.5):
    spans = []
    for r in regions:
        if r.duration < min_len:
            continue
        if r.duration <= win:
            spans.append((r.start, r.end))
            continue
        t = r.start
        while t + win < r.end:
            spans.append((t, t + win))
            t += hop
        spans.append((max(r.start, r.end - win), r.end))
    return spans


def _spectral(x: np.ndarray, num_speakers: Optional[int], max_speakers: int) -> np.ndarray:
    """Auto-tuning spectral clustering (NME-SC)."""
    n = len(x)
    if n <= 2:
        return np.zeros(n, dtype=int)
    max_k = min(max_speakers, n - 1)
    sim = (np.clip(x @ x.T, -1, 1) + 1) / 2
    sorted_rows = -np.sort(-sim, axis=1)
    best = None
    # p = neighbours kept per window. Short meetings have few windows, so the grid must not go
    # below ~5 neighbours: with p=2 the graph shatters into fragments and the eigengap is noise.
    for p in sorted({max(5, int(n * f)) for f in np.linspace(0.01, 0.25, 13)}):
        if p >= n:
            continue
        a = np.where(sim >= sorted_rows[:, p - 1 : p], sim, 0.0)
        a = (a + a.T) / 2
        np.fill_diagonal(a, 0)
        lap = np.diag(a.sum(1)) - a
        ev = np.clip(eigh(lap, eigvals_only=True, subset_by_index=[0, min(n - 1, max_k + 1)]), 0, None)
        if (ev < 1e-6).sum() > max_k:  # graph fragmented into more pieces than speakers allowed
            continue
        gaps = np.diff(ev[: max_k + 1])
        if gaps.max() <= 0:
            continue
        k = num_speakers or int(np.argmax(gaps)) + 1
        ratio = (p / n) / (gaps.max() / (ev[-1] + 1e-10) + 1e-10)
        if best is None or ratio < best[0]:
            best = (ratio, k, lap)
    if best is None:
        return np.zeros(n, dtype=int)
    _, k, lap = best
    if k == 1:
        return np.zeros(n, dtype=int)
    _, vec = eigh(lap, subset_by_index=[0, k - 1])
    return KMeans(k, n_init=10, random_state=0).fit_predict(vec)


def _cluster(x: np.ndarray, num_speakers: Optional[int], max_speakers: int) -> np.ndarray:
    n = len(x)
    if n <= MAX_CLUSTER_POINTS:
        return _spectral(x, num_speakers, max_speakers)
    idx = np.linspace(0, n - 1, MAX_CLUSTER_POINTS).astype(int)
    sub_labels = _spectral(x[idx], num_speakers, max_speakers)
    cents = np.stack([l2norm(x[idx][sub_labels == k].mean(0)) for k in sorted(set(sub_labels))])
    return np.argmax(x @ cents.T, axis=1)


def _refine(x: np.ndarray, labels: np.ndarray, durations: np.ndarray, min_share: float, min_sec: float, protect: bool):
    """Centroid re-assignment + junk-cluster folding."""
    for _ in range(3):
        ks = sorted(set(labels))
        total = durations.sum()
        if not protect and len(ks) > 1:
            keep = [k for k in ks if durations[labels == k].sum() >= max(min_sec, min_share * total)]
            if keep and len(keep) < len(ks):
                ks = keep
        cents = np.stack([l2norm(x[labels == k].mean(0)) for k in ks])
        new = np.array(ks)[np.argmax(x @ cents.T, axis=1)]
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def diarize(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    num_speakers: Optional[int] = None,
    max_speakers: int = 12,
    backend: Backend | str = "ecapa",
    window: float = 1.5,
    hop: float = 0.75,
    regions: Optional[List[Region]] = None,
    progress=None,
) -> Diarization:
    if backend == "pyannote":
        return _diarize_pyannote(audio, sr, num_speakers, max_speakers)

    regions = regions if regions is not None else speech_regions(audio, sr)
    spans = _windows(regions, window, hop)
    if not spans:
        return Diarization([], {}, regions)
    if progress:
        progress(f"Embedding {len(spans)} speech windows ({backend})")
    raw = embed_windows([audio[int(s * sr) : int(e * sr)] for s, e in spans], backend, sr)
    x = standardize(raw, backend)
    labels = _cluster(x, num_speakers, max_speakers)
    durs = np.array([e - s for s, e in spans])
    labels = _refine(x, labels, durs, min_share=0.02, min_sec=4.0, protect=bool(num_speakers))

    # Frame-level labelling: each frame takes the label of the window whose centre is closest.
    n_frames = int(np.ceil(len(audio) / sr / FRAME))
    centres = np.array([(s + e) / 2 for s, e in spans])
    frame_lab = np.full(n_frames, -1, dtype=int)
    for r in regions:
        f0, f1 = int(r.start / FRAME), min(n_frames, int(np.ceil(r.end / FRAME)))
        if f1 <= f0:
            continue
        t = (np.arange(f0, f1) + 0.5) * FRAME
        nearest = np.searchsorted(centres, t).clip(1, len(centres) - 1)
        left = centres[nearest - 1]
        right = centres[nearest]
        pick = np.where(np.abs(t - left) <= np.abs(t - right), nearest - 1, nearest)
        frame_lab[f0:f1] = labels[pick]
    # Median smoothing inside speech removes sub-second label flicker.
    smoothed = median_filter(frame_lab + 1, size=25, mode="nearest") - 1
    frame_lab = np.where(frame_lab >= 0, np.where(smoothed >= 0, smoothed, frame_lab), -1)

    # Rename clusters by order of first appearance: SPEAKER_00, SPEAKER_01, ...
    order: Dict[int, str] = {}
    for lab in frame_lab:
        if lab >= 0 and lab not in order:
            order[lab] = f"SPEAKER_{len(order):02d}"

    segments: List[Segment] = []
    cur, start = -1, 0
    for i, lab in enumerate(np.append(frame_lab, -1)):
        if lab != cur:
            if cur >= 0:
                segments.append(Segment(round(start * FRAME, 2), round(i * FRAME, 2), order[cur]))
            cur, start = lab, i

    # Centroids for identification always use ECAPA space (mfcc is evaluation-only).
    ecapa = raw if backend == "ecapa" else None
    centroids = {}
    if ecapa is not None:
        for k, name in order.items():
            centroids[name] = l2norm(ecapa[labels == k].mean(0))
    return Diarization(segments, centroids, regions)


def _diarize_pyannote(audio, sr, num_speakers, max_speakers) -> Diarization:  # pragma: no cover - needs gated model
    import torch
    from pyannote.audio import Pipeline

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("pyannote backend needs HF_TOKEN in .env and accepted model terms")
    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
    kwargs = {"num_speakers": num_speakers} if num_speakers else {"max_speakers": max_speakers}
    ann = pipe({"waveform": torch.from_numpy(audio)[None], "sample_rate": sr}, **kwargs)
    segments = [Segment(round(t.start, 2), round(t.end, 2), spk) for t, _, spk in ann.itertracks(yield_label=True)]
    segments.sort(key=lambda s: s.start)
    centroids = {}
    for spk in {s.speaker for s in segments}:
        chunks = [audio[int(s.start * sr) : int(s.end * sr)] for s in segments if s.speaker == spk and s.duration >= 1.0]
        if chunks:
            centroids[spk] = l2norm(embed_windows(chunks[:30], "ecapa", sr).mean(0))
    return Diarization(segments, centroids, [])
