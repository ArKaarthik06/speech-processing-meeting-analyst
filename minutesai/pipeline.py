"""End-to-end: audio file -> diarization -> identification -> ASR -> minutes -> database."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from minutesai.align import build_turns
from minutesai.asr import transcribe
from minutesai.audio import load_audio, speech_regions
from minutesai.config import DATA_DIR, SAMPLE_RATE, WHISPER_MODEL
from minutesai.diarization import diarize
from minutesai.minutes import generate_minutes
from minutesai.speakers import identify
from minutesai.store import Store


@dataclass
class Options:
    title: str = ""
    meeting_date: date = field(default_factory=date.today)
    attendees: Sequence[str] = ()
    num_speakers: Optional[int] = None
    language: str = "en"
    translate: bool = False
    whisper_model: str = WHISPER_MODEL
    diarizer: str = "ecapa"
    llm_provider: Optional[str] = None
    hotwords: Sequence[str] = ()


def process_meeting(
    audio_file: str | Path,
    opts: Options,
    store: Optional[Store] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> int:
    """Run the full pipeline and save the meeting. Returns the meeting id."""
    store = store or Store()
    log = progress or (lambda m: print(m, flush=True))
    timings: Dict[str, float] = {}
    t0 = time.time()

    log("Decoding audio")
    audio = load_audio(audio_file)
    duration = len(audio) / SAMPLE_RATE

    log("Detecting speech (Silero VAD)")
    regions = speech_regions(audio)
    timings["vad"] = time.time() - t0

    t = time.time()
    log("Diarizing (who spoke when)")
    dia = diarize(audio, num_speakers=opts.num_speakers, backend=opts.diarizer, regions=regions, progress=log)
    timings["diarization"] = time.time() - t

    matches = identify(dia.centroids, store.voiceprints())
    names = {lab: m.name for lab, m in matches.items()}
    names.setdefault("UNKNOWN", "Unknown")

    t = time.time()
    hot = list(dict.fromkeys([*opts.attendees, *opts.hotwords, *[m.name for m in matches.values() if m.person_id]]))
    log(f"Transcribing ({opts.whisper_model}, language={opts.language})")
    tr = transcribe(
        audio,
        model=opts.whisper_model,
        language=opts.language,
        task="translate" if opts.translate else "transcribe",
        hotwords=hot,
        progress=log,
    )
    timings["asr"] = time.time() - t
    turns = build_turns(tr.words, dia.segments)

    t = time.time()
    minutes = generate_minutes(
        turns, names, opts.meeting_date, title=opts.title, attendees=opts.attendees, provider=opts.llm_provider, progress=log
    )
    timings["minutes"] = time.time() - t
    timings["total"] = time.time() - t0

    talk = dia.speaking_time()
    speakers: List[dict] = [
        {
            "label": lab,
            "display_name": m.name,
            "person_id": m.person_id,
            "match_score": round(m.score, 3),
            "speaking_sec": round(talk.get(lab, 0.0), 1),
            "centroid": dia.centroids.get(lab),
        }
        for lab, m in matches.items()
    ]
    if any(t.speaker == "UNKNOWN" for t in turns):
        speakers.append({"label": "UNKNOWN", "display_name": "Unknown", "speaking_sec": 0.0})

    mid = store.save_meeting(
        title=minutes.get("title") or opts.title or Path(audio_file).stem,
        meeting_date=opts.meeting_date,
        audio_name=Path(audio_file).name,
        duration_sec=duration,
        language=tr.language,
        speakers=speakers,
        turns=turns,
        minutes=minutes,
        settings={
            "whisper_model": opts.whisper_model, "diarizer": opts.diarizer, "num_speakers": opts.num_speakers,
            "language": opts.language, "translate": opts.translate,
            "timings_sec": {k: round(v, 1) for k, v in timings.items()},
        },
    )
    # Keep a copy of the recording so reviewers can listen to a speaker before naming them.
    dest = DATA_DIR / "audio" / f"meeting_{mid}{Path(audio_file).suffix.lower()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(audio_file, dest)
    store.update_meeting(mid, audio_path=str(dest))
    log(f"Done in {timings['total'] / 60:.1f} min -> meeting #{mid}")
    return mid
