"""Speech-to-text with faster-whisper (CTranslate2 Whisper) + word timestamps.

Language support:
* ``language="en"`` (default) uses the English-only checkpoints (``small.en`` etc.), which
  are more accurate for English.
* Any other ISO code (``"ta"`` Tamil, ``"hi"`` Hindi, ``"te"``, ``"ml"``...) or ``"auto"``
  switches to the multilingual checkpoint of the same size. ``task="translate"`` makes
  Whisper output English text directly from non-English speech.
Whisper's Tamil/Indic accuracy is noticeably lower than English (and code-mixed
"Tanglish" is harder still) - treat it as an experimental feature.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional

import numpy as np

from minutesai.config import SAMPLE_RATE, WHISPER_DEVICE

MULTILINGUAL = {"tiny.en": "tiny", "base.en": "base", "small.en": "small", "medium.en": "medium"}
LANGUAGES = {
    "en": "English", "auto": "Auto-detect", "ta": "Tamil", "hi": "Hindi", "te": "Telugu",
    "ml": "Malayalam", "kn": "Kannada", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "ur": "Urdu",
}


@dataclass
class Word:
    start: float
    end: float
    text: str
    prob: float = 1.0


@dataclass
class Transcript:
    words: List[Word]
    language: str
    duration: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def resolve_model(model: str, language: str) -> str:
    if language != "en" and model in MULTILINGUAL:
        return MULTILINGUAL[model]
    return model


@lru_cache(maxsize=2)
def _load(model: str):
    import ctranslate2
    from faster_whisper import WhisperModel

    device = WHISPER_DEVICE
    if device == "auto":
        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    return WhisperModel(model, device=device, compute_type=compute, cpu_threads=0)


def transcribe(
    audio: np.ndarray,
    model: str = "small.en",
    language: str = "en",
    task: str = "transcribe",
    hotwords: Optional[List[str]] = None,
    progress=None,
) -> Transcript:
    """Transcribe a 16 kHz mono waveform.

    ``hotwords`` (attendee names, department jargon, course codes) are passed as Whisper's
    initial prompt, which strongly improves spelling of names and acronyms.
    """
    model_name = resolve_model(model, language)
    whisper = _load(model_name)
    prompt = None
    if hotwords:
        prompt = "Meeting attendees and terms: " + ", ".join(h for h in hotwords if h.strip()) + "."
    segments, info = whisper.transcribe(
        audio.astype(np.float32),
        language=None if language == "auto" else language,
        task=task,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,  # prevents runaway repetition loops on long audio
        initial_prompt=prompt,
        beam_size=5,
    )
    duration = len(audio) / SAMPLE_RATE
    words: List[Word] = []
    for seg in segments:
        # Hallucination guard: Whisper sometimes "hears" text in noise/silence.
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue
        for w in seg.words or []:
            token = (w.word or "").strip()
            if token:
                words.append(Word(float(w.start), float(w.end), token, float(w.probability)))
        if progress:
            progress(f"Transcribed {seg.end / 60:.1f} / {duration / 60:.1f} min")
    return Transcript(words, info.language, duration)
