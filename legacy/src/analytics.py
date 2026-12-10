"""
src/analytics.py — Speech Participation & Turn-Taking Analytics
=============================================================

Functions Defined in This File:
- `compute_speaker_analytics(diarized, turns=None)`: Aggregates per-speaker timing and speaking-rate statistics.

Key Standard Library / Project Inputs:
- `collections.defaultdict`, `DiarizedSegment` (`src.diarization`), `SpeakerTurn` (`src.asr_align`).

Step-by-Step Execution Flow:
1. Diarization Aggregation:
   - Sum total `speaking_time_sec` and count raw segments per speaker from `diarized`.
2. Transcript Turn Aggregation:
   - If aligned `turns` are provided, count total spoken `words` and conversational `turns` per speaker.
3. Metric Computation:
   - Calculate `share_percent` = `100 * speaker_time / total_speech_time`.
   - Calculate speaking rate in Words Per Minute (`wpm`) = `words / (speaking_time_sec / 60)`.
   - Return a sorted per-speaker dictionary consumed by both the UI and the LLM summarizer.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from src.asr_align import SpeakerTurn
from src.diarization import DiarizedSegment


def compute_speaker_analytics(
    diarized: List[DiarizedSegment],
    turns: List[SpeakerTurn] | None = None,
) -> Dict[str, dict]:
    """Compute speaking duration, share %, turn counts, and speaking rate (WPM)."""
    durations: Dict[str, float] = defaultdict(float)
    seg_counts: Dict[str, int] = defaultdict(int)
    for seg in diarized:
        durations[seg.speaker] += seg.duration
        seg_counts[seg.speaker] += 1

    word_counts: Dict[str, int] = defaultdict(int)
    turn_counts: Dict[str, int] = defaultdict(int)
    if turns:
        for t in turns:
            word_counts[t.speaker] += len(t.text.split())
            turn_counts[t.speaker] += 1

    total_speech = sum(durations.values())
    all_speakers = sorted(set(durations.keys()) | set(word_counts.keys()))

    stats: Dict[str, dict] = {}
    for spk in all_speakers:
        dur = durations.get(spk, 0.0)
        words = word_counts.get(spk, 0)
        t_cnt = turn_counts.get(spk, seg_counts.get(spk, 0))
        wpm = (words / (dur / 60.0)) if dur > 0.5 and words > 0 else 0.0
        stats[spk] = {
            "speaking_time_sec": round(dur, 2),
            "share_percent": round((100.0 * dur / total_speech) if total_speech > 0 else 0.0, 1),
            "turns": t_cnt,
            "words": words,
            "wpm": round(wpm, 1),
        }
    return stats
