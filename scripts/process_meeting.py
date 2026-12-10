"""Process one meeting recording from the command line.

    python scripts/process_meeting.py recording.m4a --title "Dept meeting" --date 2026-12-04 \
        --attendees "Dr. Priya Raman" "Ravi Kumar" --speakers 4
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minutesai.config import OUTPUTS_DIR, WHISPER_MODEL  # noqa: E402
from minutesai.export import minutes_markdown, transcript_text  # noqa: E402
from minutesai.pipeline import Options, process_meeting  # noqa: E402
from minutesai.store import Store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("--title", default="")
    ap.add_argument("--date", type=date.fromisoformat, default=date.today())
    ap.add_argument("--attendees", nargs="*", default=[])
    ap.add_argument("--speakers", type=int, default=None, help="number of speakers, if known")
    ap.add_argument("--language", default="en", help="en (default), auto, ta, hi, ...")
    ap.add_argument("--translate", action="store_true", help="output English text for non-English speech")
    ap.add_argument("--whisper", default=WHISPER_MODEL)
    ap.add_argument("--llm", default=None, help="auto | ollama | openrouter | groq | openai | offline")
    ap.add_argument("--db", type=Path, default=None)
    args = ap.parse_args()

    store = Store(args.db) if args.db else Store()
    mid = process_meeting(
        args.audio,
        Options(title=args.title, meeting_date=args.date, attendees=args.attendees, num_speakers=args.speakers,
                language=args.language, translate=args.translate, whisper_model=args.whisper, llm_provider=args.llm),
        store,
    )
    m = store.meeting(mid)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    stem = OUTPUTS_DIR / f"meeting_{mid}"
    stem.with_suffix(".md").write_text(minutes_markdown(m), encoding="utf-8")
    Path(f"{stem}_transcript.txt").write_text(transcript_text(m), encoding="utf-8")
    print(f"Minutes    -> {stem}.md\nTranscript -> {stem}_transcript.txt")


if __name__ == "__main__":
    main()
