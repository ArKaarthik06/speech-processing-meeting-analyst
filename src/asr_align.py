"""
src/asr_align.py — Automatic Speech Recognition (Faster-Whisper GPU/CPU) & Speaker Alignment
============================================================================================

Functions & Classes Defined in This File:
- `WordTimestamp`: Dataclass storing a transcribed word and its `[start_sec, end_sec]` timestamps.
- `ASRSegment`: Dataclass storing a Whisper utterance segment (`start_sec`, `end_sec`, `text`, `words`).
- `SpeakerTurn`: Dataclass storing a merged speaker utterance (`start_sec`, `end_sec`, `speaker`, `text`).
- `_register_cuda_dlls()`: Registers NVIDIA `cublas`/`cudnn` wheel DLL directories on Windows so CTranslate2 finds them.
- `_load_whisper_model(model_size="base")`: Loads and caches `WhisperModel`, preferring CUDA (`float16`) when available with CPU (`int8`) fallback.
- `transcribe_audio(audio, sr=16000, model_size="base", language="en", vad_filter=False)`: Runs Whisper ASR with word timestamps.
- `transcribe_segments(audio, sr=16000, model_size="base", language="en", vad_filter=True)`: Returns both `ASRSegment` list and `WordTimestamp` list.
- `_match_speaker_for_interval(start_sec, end_sec, diarized)`: Assigns a word interval to the speaker with max overlap.
- `align_transcript_with_speakers(words, diarized, max_gap_sec=1.2)`: Merges words into speaker-attributed turns.
- `format_transcript(turns)` / `_fmt_time(sec)`: Formats turns as `[HH:MM:SS.ss]` or `[MM:SS.ss]` Speaker: Text.

Key External Libraries Used:
- `faster_whisper.WhisperModel`, `ctranslate2`, `numpy`.

Step-by-Step Execution Flow:
1. GPU / CPU Device Resolution (`_load_whisper_model`):
   - Register any `nvidia/*/bin` directories in Python site-packages so `cublas64_12.dll` is discoverable.
   - If `ctranslate2.get_cuda_device_count() > 0` and CUDA runtime initializes cleanly, load Whisper in `float16` on GPU;
     otherwise fall back cleanly to `int8` on CPU.
2. Transcription (`transcribe_segments` / `transcribe_audio`):
   - Run Faster-Whisper with `word_timestamps=True` (and optional `vad_filter=True` for long podcasts).
3. Word-to-Speaker Alignment (`_match_speaker_for_interval` -> `align_transcript_with_speakers`):
   - Match each word to the diarized segment with maximum temporal overlap and merge consecutive same-speaker words into turns.
4. Formatting (`format_transcript`):
   - Render turns with clean timestamps ready for transcripts and LLM summarization.
"""

from __future__ import annotations

import os
import site
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

from src.audio_utils import TARGET_SR
from src.diarization import DiarizedSegment


@dataclass
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float


@dataclass
class ASRSegment:
    start_sec: float
    end_sec: float
    text: str
    words: List[WordTimestamp]


@dataclass
class SpeakerTurn:
    start_sec: float
    end_sec: float
    speaker: str
    text: str


def _register_cuda_dlls() -> None:
    """Register pip-installed NVIDIA CUDA DLL folders on Windows."""
    if os.name != "nt":
        return
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    for sp in roots:
        nvidia_dir = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia_dir):
            continue
        for sub in os.listdir(nvidia_dir):
            bin_dir = os.path.join(nvidia_dir, sub, "bin")
            if os.path.isdir(bin_dir):
                try:
                    os.add_dll_directory(bin_dir)
                except OSError:
                    pass
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")


@lru_cache(maxsize=4)
def _load_whisper_model(model_size: str = "base", prefer_gpu: bool = True):
    import ctranslate2
    from faster_whisper import WhisperModel

    _register_cuda_dlls()
    if prefer_gpu and ctranslate2.get_cuda_device_count() > 0:
        for ctype in ("float16", "int8_float16", "float32"):
            try:
                model = WhisperModel(model_size, device="cuda", compute_type=ctype)
                # Probe a tiny silent buffer to verify cublas/cudnn DLLs actually load
                segs, _ = model.transcribe(np.zeros(TARGET_SR, dtype=np.float32), language="en")
                list(segs)
                return model, f"cuda:{ctype}"
            except Exception:
                continue

    return WhisperModel(model_size, device="cpu", compute_type="int8"), "cpu:int8"


def get_whisper_device_info(model_size: str = "base") -> str:
    """Return active device/compute_type string for Faster-Whisper."""
    _, device_info = _load_whisper_model(model_size=model_size)
    return device_info


def transcribe_segments(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    model_size: str = "base",
    language: Optional[str] = "en",
    vad_filter: bool = False,
) -> Tuple[List[ASRSegment], List[WordTimestamp], str]:
    """Run Faster-Whisper ASR returning utterance segments, word timestamps, and full text."""
    if sr != TARGET_SR:
        raise ValueError(f"Expected {TARGET_SR} Hz audio, got {sr}")

    model, _ = _load_whisper_model(model_size=model_size)
    segments, _ = model.transcribe(
        audio.astype(np.float32),
        language=language,
        word_timestamps=True,
        vad_filter=vad_filter,
    )

    asr_segments: List[ASRSegment] = []
    words: List[WordTimestamp] = []
    full_texts: List[str] = []

    for seg in segments:
        seg_text = seg.text.strip()
        if seg_text:
            full_texts.append(seg_text)
        seg_words: List[WordTimestamp] = []
        if getattr(seg, "words", None):
            for w in seg.words:
                token = (w.word or "").strip()
                if token:
                    wt = WordTimestamp(
                        word=token,
                        start_sec=float(w.start),
                        end_sec=float(w.end),
                    )
                    seg_words.append(wt)
                    words.append(wt)
        elif seg_text:
            wt = WordTimestamp(
                word=seg_text,
                start_sec=float(seg.start),
                end_sec=float(seg.end),
            )
            seg_words.append(wt)
            words.append(wt)

        if seg_text or seg_words:
            asr_segments.append(
                ASRSegment(
                    start_sec=float(seg.start),
                    end_sec=float(seg.end),
                    text=seg_text,
                    words=seg_words,
                )
            )

    return asr_segments, words, " ".join(full_texts)


def transcribe_audio(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    model_size: str = "base",
    language: Optional[str] = "en",
    vad_filter: bool = False,
) -> Tuple[List[WordTimestamp], str]:
    """Run Faster-Whisper ASR with word-level timestamps."""
    _, words, full_text = transcribe_segments(
        audio, sr=sr, model_size=model_size, language=language, vad_filter=vad_filter
    )
    return words, full_text


def _match_speaker_for_interval(
    start_sec: float,
    end_sec: float,
    diarized: List[DiarizedSegment],
) -> str:
    """Assign speaker with largest temporal overlap (or nearest segment if in pause)."""
    if not diarized:
        return "Unknown"

    best_spk = "Unknown"
    best_overlap = 0.0
    for seg in diarized:
        if seg.end_sec < start_sec:
            continue
        if seg.start_sec > end_sec and best_overlap > 0.0:
            break
        overlap = max(0.0, min(end_sec, seg.end_sec) - max(start_sec, seg.start_sec))
        if overlap > best_overlap:
            best_overlap = overlap
            best_spk = seg.speaker

    if best_overlap > 0.0:
        return best_spk

    mid = 0.5 * (start_sec + end_sec)
    nearest = min(
        diarized,
        key=lambda seg: min(abs(mid - seg.start_sec), abs(mid - seg.end_sec)),
    )
    return nearest.speaker


def align_transcript_with_speakers(
    words: List[WordTimestamp],
    diarized: List[DiarizedSegment],
    max_gap_sec: float = 1.2,
) -> List[SpeakerTurn]:
    """Merge word-level ASR timestamps with diarization segments into speaker turns."""
    if not words:
        return []

    diarized_sorted = sorted(diarized, key=lambda s: s.start_sec)
    turns: List[SpeakerTurn] = []
    for w in words:
        spk = _match_speaker_for_interval(w.start_sec, w.end_sec, diarized_sorted)
        if (
            turns
            and turns[-1].speaker == spk
            and (w.start_sec - turns[-1].end_sec) <= max_gap_sec
        ):
            turns[-1].end_sec = max(turns[-1].end_sec, w.end_sec)
            turns[-1].text = f"{turns[-1].text} {w.word}".strip()
        else:
            turns.append(
                SpeakerTurn(
                    start_sec=round(w.start_sec, 2),
                    end_sec=round(w.end_sec, 2),
                    speaker=spk,
                    text=w.word,
                )
            )

    for turn in turns:
        turn.start_sec = round(turn.start_sec, 2)
        turn.end_sec = round(turn.end_sec, 2)
    return turns


def format_transcript(turns: List[SpeakerTurn]) -> str:
    """Format speaker turns into readable meeting transcript."""
    lines: List[str] = []
    for t in turns:
        lines.append(f"[{_fmt_time(t.start_sec)} - {_fmt_time(t.end_sec)}] {t.speaker}: {t.text}")
    return "\n".join(lines)


def _fmt_time(sec: float) -> str:
    total_sec = max(0.0, sec)
    hours = int(total_sec // 3600)
    mins = int((total_sec % 3600) // 60)
    rem = total_sec - hours * 3600 - mins * 60
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{rem:05.2f}"
    return f"{mins:02d}:{rem:05.2f}"
