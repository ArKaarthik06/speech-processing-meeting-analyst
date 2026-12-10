"""Attach each ASR word to a diarization speaker and group words into speaker turns."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import List, Sequence

from minutesai.asr import Word
from minutesai.diarization import Segment


@dataclass
class Turn:
    start: float
    end: float
    speaker: str  # diarization label, e.g. SPEAKER_01
    text: str


def assign_speakers(words: Sequence[Word], segments: Sequence[Segment], max_snap: float = 1.0) -> List[str]:
    """Speaker with the largest overlap; if a word falls in a gap, snap to the nearest
    segment within ``max_snap`` seconds, else 'UNKNOWN'."""
    segs = sorted(segments, key=lambda s: s.start)
    starts = [s.start for s in segs]
    out = []
    for w in words:
        i = bisect_right(starts, w.end)
        best, best_ov = None, 0.0
        for s in segs[max(0, i - 8) : i]:  # only nearby segments can overlap
            ov = min(w.end, s.end) - max(w.start, s.start)
            if ov > best_ov:
                best, best_ov = s.speaker, ov
        if best is None:
            mid = (w.start + w.end) / 2
            near = [s for s in segs[max(0, i - 3) : i + 2]]
            if near:
                s = min(near, key=lambda s: min(abs(mid - s.start), abs(mid - s.end)))
                if min(abs(mid - s.start), abs(mid - s.end)) <= max_snap:
                    best = s.speaker
        out.append(best or "UNKNOWN")
    return out


def build_turns(words: Sequence[Word], segments: Sequence[Segment], max_gap: float = 1.5) -> List[Turn]:
    labels = assign_speakers(words, segments)
    turns: List[Turn] = []
    for w, spk in zip(words, labels):
        if turns and turns[-1].speaker == spk and w.start - turns[-1].end <= max_gap:
            turns[-1].end = w.end
            turns[-1].text += " " + w.text
        else:
            turns.append(Turn(round(w.start, 2), round(w.end, 2), spk, w.text))
    for t in turns:
        t.end = round(t.end, 2)
    return turns


def fmt_ts(sec: float) -> str:
    sec = int(max(0, sec))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
