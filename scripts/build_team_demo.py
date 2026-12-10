"""Build a 2-meeting department-council demo with macOS text-to-speech voices and run MinutesAI.

    python scripts/build_team_demo.py            # -> MinutesAI_demo/

Meeting 1: introductions, agenda, tasks with deadlines; room noise + an unmuted-mic keyboard burst.
  After processing, the speaker names suggested from self-introductions are applied with
  "consent" (voiceprints saved), exactly what a secretary would do in the Speakers tab.
Meeting 2 (two weeks later): same people, no introductions, plus an un-enrolled visitor.
  Tests automatic recognition, Guest handling, and the tracker across meetings.
Also processes one real AMI corpus meeting for comparison.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minutesai.audio import load_audio, save_wav  # noqa: E402
from minutesai.config import PROJECT_ROOT, SAMPLE_RATE  # noqa: E402
from minutesai.export import minutes_markdown, transcript_text  # noqa: E402
from minutesai.pipeline import Options, process_meeting  # noqa: E402
from minutesai.store import Store  # noqa: E402

OUT = PROJECT_ROOT / "MinutesAI_demo"
VOICES = {
    "Lakshmi": "Karen",    # Dr. Lakshmi Narayanan, Head of Department (chair)
    "Ravi": "Rishi",       # Prof. Ravi Kumar, exam coordinator
    "Priya": "Moira",      # Ms. Priya Menon, lab in-charge
    "Arjun": "Aman (English (India))",  # Arjun, student representative
    "Suresh": "Daniel",    # Mr. Suresh, accounts office (meeting 2 only, never enrolled)
}

MEETING_1 = [
    ("Lakshmi", "Good afternoon everyone. I'm Lakshmi Narayanan, head of the department, and I'll chair today's council meeting. Let's start with a quick round of introductions for the record."),
    ("Ravi", "Hello, I'm Ravi Kumar, the exam coordinator for this semester."),
    ("Priya", "Hi, I'm Priya Menon. I'm in charge of the electronics lab."),
    ("Arjun", "Good afternoon, I'm Arjun, the student representative from the third year."),
    ("Lakshmi", "Thank you. We have four items today: the end semester exam timetable, the lab equipment budget, the NAAC documentation, and student feedback. Ravi, please start with the timetable."),
    ("Ravi", "Sure. The university has asked us to finish all theory exams before January twenty third. I propose we start on January fifth, with one paper every two days, so students get a gap for preparation."),
    ("Arjun", "The students would really appreciate the gap. But please avoid scheduling two lab exams in the same week, last semester that was very stressful."),
    ("Ravi", "That's fair. I can put the lab exams in the first week and the theory papers after that."),
    ("Lakshmi", "Good. So we agree that the end semester exams will start on January fifth. Ravi, can you circulate the draft timetable to all faculty by Wednesday?"),
    ("Ravi", "Yes, I'll send the draft timetable by Wednesday."),
    ("Lakshmi", "Next, the lab budget. Priya?"),
    ("Priya", "Two of our oscilloscopes are not working and the signal generators are more than ten years old. I need about four lakh rupees to replace them."),
    ("Lakshmi", "The department can approve up to four lakh for lab equipment this year. Priya, please collect three quotations from vendors and send them to me by the fifteenth of December."),
    ("Priya", "Okay, I'll get the three quotations by December fifteenth."),
    ("Lakshmi", "Now, NAAC. The IQAC needs our criterion three data on research publications. I'll compile it myself and send it to the IQAC office before the end of the month."),
    ("Ravi", "Should we also include the faculty development programmes we attended?"),
    ("Lakshmi", "Yes, good point. Everyone please email me your FDP certificates by next Friday."),
    ("Lakshmi", "Finally, student feedback. Arjun?"),
    ("Arjun", "Students asked for the library to stay open until eight in the evening during exams. I can collect the feedback forms from all sections and give a summary."),
    ("Lakshmi", "Please do. Arjun, submit the feedback summary by next Friday, and I will take the library request to the principal."),
    ("Arjun", "Sure, I will do that."),
    ("Lakshmi", "One open question is whether the lab exams can be held on Saturdays. Let's discuss that next time. Our next meeting will be on December eighteenth at three PM. Thank you all."),
]

MEETING_2 = [
    ("Lakshmi", "Good afternoon. Let's begin with the action items from our last meeting. Ravi, the timetable?"),
    ("Ravi", "I circulated the draft timetable last Wednesday. Two faculty members asked to swap their papers, so the final version will go out tomorrow."),
    ("Lakshmi", "Good. Priya, the quotations?"),
    ("Priya", "I have two quotations so far. The third vendor is sending theirs on Monday, so I need a few more days. I can submit all three by December twenty second."),
    ("Lakshmi", "That's fine. Today we also have Mr. Suresh from the accounts office to explain the purchase procedure."),
    ("Suresh", "Thank you madam. For any purchase above two lakh rupees, we need a purchase committee approval and a comparative statement of the quotations. Please send the comparative statement to the accounts office at least one week before placing the order."),
    ("Priya", "Understood. I will prepare the comparative statement along with the quotations."),
    ("Lakshmi", "Arjun, what about the feedback?"),
    ("Arjun", "I submitted the summary last week. Most students are happy with the timetable gap. The library request is still pending."),
    ("Lakshmi", "I spoke to the principal and the library will stay open until eight PM from January second. So that is decided. Arjun, please inform all the class representatives by Monday."),
    ("Arjun", "Yes madam, I'll inform them by Monday."),
    ("Ravi", "About the Saturday lab exams, I checked with the lab staff and they are available, so we can hold lab exams on two Saturdays."),
    ("Lakshmi", "Then we decide to hold lab exams on Saturdays, January tenth and January seventeenth. Ravi, please update the timetable accordingly. Thank you everyone."),
]


def tts(voice: str, text: str, tmp: Path, i: int) -> np.ndarray:
    aiff = tmp / f"{i}.aiff"
    subprocess.run(["say", "-v", voice, "-r", "185", "-o", str(aiff), text], check=True)
    a = load_audio(aiff)
    return a * np.random.default_rng(i).uniform(0.55, 0.9)  # people speak at different loudness


def render(script, path: Path, seed: int, keyboard_at: int | None = None) -> list[dict]:
    rng = np.random.default_rng(seed)
    tmp = Path(tempfile.mkdtemp())
    parts, truth, t = [np.zeros(int(1.0 * SAMPLE_RATE), np.float32)], [], 1.0
    for i, (who, text) in enumerate(script):
        if keyboard_at is not None and i == keyboard_at:
            # Someone forgot to mute: 3 s of keyboard clicks.
            kb = np.zeros(3 * SAMPLE_RATE, np.float32)
            for c in rng.integers(0, len(kb) - 400, 40):
                kb[c : c + 400] += rng.standard_normal(400).astype(np.float32) * np.exp(-np.arange(400) / 60) * 0.5
            parts.append(kb)
            t += 3.0
        a = tts(VOICES[who], text, tmp, seed * 100 + i)
        truth.append({"start": round(t, 2), "end": round(t + len(a) / SAMPLE_RATE, 2), "speaker": who, "text": text})
        parts.append(a)
        gap = rng.uniform(0.4, 1.1)
        parts.append(np.zeros(int(gap * SAMPLE_RATE), np.float32))
        t += len(a) / SAMPLE_RATE + gap
    audio = np.concatenate(parts)
    audio += 0.004 * rng.standard_normal(len(audio)).astype(np.float32)  # room/fan noise
    wav = save_wav(path.with_suffix(".wav"), audio)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "64k", str(path.with_suffix(".m4a"))], check=True)
    wav.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    return truth


def export(store: Store, mid: int, folder: Path) -> None:
    m = store.meeting(mid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "minutes.md").write_text(minutes_markdown(m), encoding="utf-8")
    (folder / "transcript.txt").write_text(transcript_text(m), encoding="utf-8")
    spk = "\n".join(f"- {s['label']}: **{s['display_name']}**  ({s['speaking_sec'] or 0:.0f} s, match score {s['match_score'] or 0:.2f})"
                    for s in m["speakers"] if s["label"] != "UNKNOWN")
    (folder / "speakers.md").write_text(f"# Speakers detected\n\n{spk}\n", encoding="utf-8")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "audio").mkdir(parents=True)
    store = Store(OUT / "minutesai_demo.sqlite3")

    import json

    print("== Rendering audio", flush=True)
    t1 = render(MEETING_1, OUT / "audio" / "1_department_council_2026-12-04", seed=1, keyboard_at=11)
    t2 = render(MEETING_2, OUT / "audio" / "2_department_council_2026-12-18", seed=2)
    (OUT / "audio" / "ground_truth_scripts.json").write_text(json.dumps({"meeting_1": t1, "meeting_2": t2}, indent=2))

    print("== Meeting 1", flush=True)
    m1 = process_meeting(OUT / "audio" / "1_department_council_2026-12-04.m4a",
                         Options(title="Department Council - December", meeting_date=date(2026, 12, 4)), store)
    export(store, m1, OUT / "1_department_council_2026-12-04")

    # Secretary review: apply the names the system suggested from self-introductions, with consent.
    meeting = store.meeting(m1)
    applied = []
    for s in meeting["minutes"].get("speaker_names", []):
        label = next((x["label"] for x in meeting["speakers"] if x["display_name"] == s["speaker"]), None)
        if label:
            store.rename_speaker(m1, label, s["name"], enroll_voice=True)
            applied.append(f"{s['speaker']} -> {s['name']}  (evidence: \"{s['evidence']}\")")
    (OUT / "1_department_council_2026-12-04" / "review_log.txt").write_text(
        "Names applied from the system's suggestions (voiceprints saved with consent):\n" + "\n".join(applied) + "\n")
    export(store, m1, OUT / "1_department_council_2026-12-04_after_review")

    print("== Meeting 2", flush=True)
    m2 = process_meeting(OUT / "audio" / "2_department_council_2026-12-18.m4a",
                         Options(title="Department Council - follow-up", meeting_date=date(2026, 12, 18)), store)
    export(store, m2, OUT / "2_department_council_2026-12-18")

    print("== Real AMI meeting", flush=True)
    ami_wav = PROJECT_ROOT / "data" / "ami" / "audio" / "IS1009b.Mix-Headset.wav"
    if ami_wav.exists():
        m3 = process_meeting(ami_wav, Options(title="AMI IS1009b (real recorded meeting)", meeting_date=date(2026, 12, 6)), store)
        export(store, m3, OUT / "3_real_meeting_AMI_IS1009b")

    import pandas as pd

    acts = pd.DataFrame(store.actions())[["id", "meeting_title", "meeting_date", "task", "owner", "due_text", "due_date", "priority", "status", "evidence"]]
    acts.to_csv(OUT / "action_tracker.csv", index=False)
    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
