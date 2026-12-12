"""
src/diarization.py — Speaker Diarization & Diarization Error Rate (DER) Evaluation
==================================================================================

Functions & Classes Defined in This File:
- `DiarizedSegment`: Dataclass representing a speaker turn (`start_sec`, `end_sec`, `speaker`, `confidence`).
- `DERReport`: Dataclass holding `der`, `missed_speech`, `false_alarm`, `speaker_confusion`, and `total_speech_sec`.
- `diarize_audio(...)`: Main diarization pipeline combining VAD, sliding-window embeddings, identification/clustering, and smoothing.
- `compute_der(reference, hypothesis, grid_sec=0.01, collar_sec=0.0)`: Computes frame-level Diarization Error Rate.

Key External & Project Functions Used:
- `detect_speech_segments` (`src.audio_utils`), `extract_speaker_embedding`, `l2_normalize` (`src.speaker_features`),
  `SpeakerDatabase.identify_embedding` (`src.speaker_db`), `sklearn.cluster.AgglomerativeClustering`.

Step-by-Step Execution Flow:
1. Voice Activity Detection (`diarize_audio`):
   - Detect all voiced intervals in the meeting recording with `detect_speech_segments`.
2. Sliding-Window Embedding Extraction:
   - Slide a 1.5 s window (0.5 s hop) across each voiced interval and extract a speaker embedding per window.
3. Speaker Assignment (Hybrid Supervised / Unsupervised):
   - Supervised mode (when speakers are enrolled in `SpeakerDatabase`): score each window against enrolled voiceprints.
   - Cluster mode (when no DB is present or `mode="cluster"`): group embeddings using cosine-distance `AgglomerativeClustering`,
     compute each cluster centroid, and match centroids to enrolled speakers (or assign `Speaker_1`, `Speaker_2`, ...).
4. Timeline Voting & Temporal Smoothing:
   - Project overlapping window votes onto a 50 ms timeline grid and apply a 5-bin (~250 ms) majority filter to remove flicker.
   - Collapse contiguous active bins into `DiarizedSegment` turns, merging same-speaker gaps <= 0.25 s and dropping blips < 0.15 s.
5. DER Evaluation (`compute_der`):
   - Sample reference and hypothesis segments on a 10 ms grid (excluding optional boundary collars).
   - Count missed speech, false alarms, and speaker confusion frames, returning `DER = (Missed + FA + Confusion) / Total_Ref`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from src.audio_utils import TARGET_SR, detect_speech_segments
from src.speaker_db import SpeakerDatabase
from src.speaker_features import (
    EmbeddingMethod,
    extract_speaker_embedding,
    l2_normalize,
)


@dataclass
class DiarizedSegment:
    """A speaker-attributed time interval."""

    start_sec: float
    end_sec: float
    speaker: str
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class DERReport:
    """Standard Diarization Error Rate breakdown."""

    der: float
    missed_speech: float
    false_alarm: float
    speaker_confusion: float
    total_speech_sec: float


def diarize_audio(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    speaker_db: Optional[SpeakerDatabase] = None,
    method: EmbeddingMethod = "wavlm",
    window_sec: float = 1.5,
    hop_sec: float = 0.5,
    min_window_sec: float = 0.5,
    similarity_threshold: float = 0.25,
    num_speakers: Optional[int] = None,
    distance_threshold: float = 0.45,
    mode: str = "hybrid",
) -> List[DiarizedSegment]:
    """Perform speaker diarization on a meeting waveform.

    Modes:
      - 'supervised': directly match each sliding window to enrolled SpeakerDatabase.
      - 'cluster': cluster windows with AgglomerativeClustering, then map clusters
        to SpeakerDatabase (or Speaker_0, Speaker_1, ... if un-enrolled).
      - 'hybrid' (default): if speaker_db has >= 1 speaker, use supervised matching
        with temporal smoothing; otherwise fall back to unsupervised clustering.
    """
    speech_segs = detect_speech_segments(audio, sr=sr)
    if not speech_segs:
        return []

    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    min_samples = int(min_window_sec * sr)

    window_records: List[Tuple[float, float, np.ndarray]] = []
    for seg in speech_segs:
        seg_len = seg.end_sample - seg.start_sample
        if seg_len <= win_samples:
            chunk = audio[seg.start_sample : seg.end_sample]
            emb = extract_speaker_embedding(chunk, sr=sr, method=method)
            window_records.append((seg.start_sec, seg.end_sec, emb))
            continue

        pos = seg.start_sample
        while pos < seg.end_sample:
            end_pos = min(seg.end_sample, pos + win_samples)
            if end_pos - pos < min_samples and window_records:
                break
            chunk = audio[pos:end_pos]
            emb = extract_speaker_embedding(chunk, sr=sr, method=method)
            window_records.append((pos / sr, end_pos / sr, emb))
            if end_pos == seg.end_sample:
                break
            pos += hop_samples

    if not window_records:
        return []

    use_supervised = mode == "supervised" or (
        mode == "hybrid" and speaker_db is not None and len(speaker_db.embeddings) > 0
    )

    raw_labels: List[Tuple[float, float, str, float, float]] = []
    if use_supervised and speaker_db is not None and len(speaker_db.embeddings) > 0:
        for s_t, e_t, emb in window_records:
            res = speaker_db.identify_embedding(emb, threshold=similarity_threshold)
            sorted_vals = sorted(res.all_scores.values(), reverse=True)
            margin = (sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) > 1 else res.score
            weight = max(0.02, margin + 0.02)
            raw_labels.append((s_t, e_t, res.speaker, res.score, weight))
    else:
        embs = np.stack([rec[2] for rec in window_records], axis=0)
        if len(embs) == 1:
            cluster_ids = np.array([0])
        else:
            if num_speakers is not None and num_speakers >= 1:
                n_clust = min(num_speakers, len(embs))
                clustering = AgglomerativeClustering(
                    n_clusters=n_clust,
                    metric="cosine",
                    linkage="average",
                )
            else:
                clustering = AgglomerativeClustering(
                    n_clusters=None,
                    distance_threshold=distance_threshold,
                    metric="cosine",
                    linkage="average",
                )
            cluster_ids = clustering.fit_predict(embs)

        cluster_to_name: Dict[int, Tuple[str, float]] = {}
        for cid in sorted(set(int(c) for c in cluster_ids)):
            mask = cluster_ids == cid
            centroid = l2_normalize(np.mean(embs[mask], axis=0))
            if speaker_db is not None and len(speaker_db.embeddings) > 0:
                res = speaker_db.identify_embedding(centroid, threshold=similarity_threshold)
                name = res.speaker if res.is_known else f"Speaker_{cid + 1}"
                cluster_to_name[cid] = (name, res.score)
            else:
                cluster_to_name[cid] = (f"Speaker_{cid + 1}", 1.0)

        for (s_t, e_t, _), cid in zip(window_records, cluster_ids):
            name, conf = cluster_to_name[int(cid)]
            raw_labels.append((s_t, e_t, name, conf, max(0.1, conf)))

    # Resolve overlapping sliding-window votes on a 50ms timeline grid
    total_dur = max(e for _, e, _, _, _ in raw_labels)
    step = 0.05
    n_bins = max(1, int(np.ceil(total_dur / step)))
    speakers_list = sorted({lbl for _, _, lbl, _, _ in raw_labels})
    spk_to_idx = {s: i for i, s in enumerate(speakers_list)}

    votes = np.zeros((n_bins, len(speakers_list)), dtype=np.float32)
    confs = np.zeros((n_bins, len(speakers_list)), dtype=np.float32)
    active = np.zeros(n_bins, dtype=bool)

    for s_t, e_t, spk, conf, weight in raw_labels:
        i0 = max(0, int(np.floor(s_t / step)))
        i1 = min(n_bins, int(np.ceil(e_t / step)))
        idx = spk_to_idx[spk]
        votes[i0:i1, idx] += weight
        confs[i0:i1, idx] = np.maximum(confs[i0:i1, idx], conf)
        active[i0:i1] = True

    # Majority-smooth active bins over a 9-bin (~450ms) window to remove flicker
    bin_labels: List[Optional[str]] = [None] * n_bins
    bin_confs: List[float] = [0.0] * n_bins
    for b in range(n_bins):
        if not active[b]:
            continue
        lo = max(0, b - 4)
        hi = min(n_bins, b + 5)
        agg = votes[lo:hi].sum(axis=0)
        best_i = int(np.argmax(agg))
        bin_labels[b] = speakers_list[best_i]
        bin_confs[b] = float(confs[b, best_i])

    # Convert active bins back into merged DiarizedSegments
    segments: List[DiarizedSegment] = []
    cur_spk: Optional[str] = None
    cur_start = 0.0
    cur_confs: List[float] = []

    for b in range(n_bins):
        lbl = bin_labels[b]
        t0 = b * step
        if lbl is None:
            if cur_spk is not None:
                segments.append(
                    DiarizedSegment(
                        start_sec=round(cur_start, 3),
                        end_sec=round(t0, 3),
                        speaker=cur_spk,
                        confidence=round(float(np.mean(cur_confs)), 4),
                    )
                )
                cur_spk = None
                cur_confs = []
            continue

        if cur_spk is None:
            cur_spk = lbl
            cur_start = t0
            cur_confs = [bin_confs[b]]
        elif lbl == cur_spk:
            cur_confs.append(bin_confs[b])
        else:
            segments.append(
                DiarizedSegment(
                    start_sec=round(cur_start, 3),
                    end_sec=round(t0, 3),
                    speaker=cur_spk,
                    confidence=round(float(np.mean(cur_confs)), 4),
                )
            )
            cur_spk = lbl
            cur_start = t0
            cur_confs = [bin_confs[b]]

    if cur_spk is not None:
        segments.append(
            DiarizedSegment(
                start_sec=round(cur_start, 3),
                end_sec=round(min(total_dur, n_bins * step), 3),
                speaker=cur_spk,
                confidence=round(float(np.mean(cur_confs)), 4),
            )
        )

    # Merge adjacent same-speaker segments separated by tiny pauses (< 0.25s)
    merged: List[DiarizedSegment] = []
    for seg in segments:
        if seg.duration < 0.15:
            continue
        if merged and merged[-1].speaker == seg.speaker and (seg.start_sec - merged[-1].end_sec) <= 0.25:
            prev = merged[-1]
            total_d = prev.duration + seg.duration
            avg_conf = (prev.confidence * prev.duration + seg.confidence * seg.duration) / max(1e-6, total_d)
            merged[-1] = DiarizedSegment(
                start_sec=prev.start_sec,
                end_sec=seg.end_sec,
                speaker=prev.speaker,
                confidence=round(avg_conf, 4),
            )
        else:
            merged.append(seg)

    return merged


def compute_der(
    reference: List[DiarizedSegment],
    hypothesis: List[DiarizedSegment],
    grid_sec: float = 0.01,
    collar_sec: float = 0.0,
) -> DERReport:
    """Compute Diarization Error Rate (DER) on a fine temporal grid.

    DER = (Missed Speech + False Alarm + Speaker Confusion) / Total Reference Speech
    """
    max_t = 0.0
    for seg in reference + hypothesis:
        max_t = max(max_t, seg.end_sec)
    if max_t <= 0.0:
        return DERReport(0.0, 0.0, 0.0, 0.0, 0.0)

    n_frames = int(np.ceil(max_t / grid_sec))
    ref_labels: List[Optional[str]] = [None] * n_frames
    hyp_labels: List[Optional[str]] = [None] * n_frames
    collar_mask = np.zeros(n_frames, dtype=bool)

    for seg in reference:
        i0 = max(0, int(np.floor(seg.start_sec / grid_sec)))
        i1 = min(n_frames, int(np.ceil(seg.end_sec / grid_sec)))
        for i in range(i0, i1):
            ref_labels[i] = seg.speaker
        if collar_sec > 0:
            c_frames = int(round(collar_sec / grid_sec))
            collar_mask[max(0, i0 - c_frames) : min(n_frames, i0 + c_frames)] = True
            collar_mask[max(0, i1 - c_frames) : min(n_frames, i1 + c_frames)] = True

    for seg in hypothesis:
        i0 = max(0, int(np.floor(seg.start_sec / grid_sec)))
        i1 = min(n_frames, int(np.ceil(seg.end_sec / grid_sec)))
        for i in range(i0, i1):
            hyp_labels[i] = seg.speaker

    total_ref = 0
    missed = 0
    false_alarm = 0
    confusion = 0

    for i in range(n_frames):
        if collar_mask[i]:
            continue
        r = ref_labels[i]
        h = hyp_labels[i]
        if r is not None:
            total_ref += 1
            if h is None:
                missed += 1
            elif h != r:
                confusion += 1
        else:
            if h is not None:
                false_alarm += 1

    if total_ref == 0:
        return DERReport(0.0, 0.0, 0.0, 0.0, 0.0)

    return DERReport(
        der=round((missed + false_alarm + confusion) / total_ref, 4),
        missed_speech=round(missed / total_ref, 4),
        false_alarm=round(false_alarm / total_ref, 4),
        speaker_confusion=round(confusion / total_ref, 4),
        total_speech_sec=round(total_ref * grid_sec, 3),
    )
