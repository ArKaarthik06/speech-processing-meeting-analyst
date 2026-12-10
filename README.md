# MinutesAI – Smart Meeting Notes & Action-Item Tracker

> Problem 14.001 (SAH/2026/S-4/0009) · Academic Administration / Department Office
> *An AI tool that transcribes meeting audio, generates structured minutes, and extracts action
> items with assigned owners and due dates, trackable to closure.*

MinutesAI takes a meeting recording and produces:

- a **speaker-attributed transcript** ("who said what, when"),
- **structured minutes**: summary, agenda/discussion per topic, decisions, open questions,
- **action items** with **owner**, **due date** (resolved to a real calendar date), priority,
  and a **verbatim evidence quote + timestamp** so every item can be verified,
- a persistent **action tracker** (open → in progress → done/cancelled, overdue flags, full
  change history), **full-text search** across all past meetings, and Markdown/CSV export.

Everything runs **locally by default**: speech models run on your machine, and the minutes are
written by a local LLM through [Ollama](https://ollama.com), so department discussions never
leave the computer. Cloud LLMs (OpenRouter / Groq / OpenAI) are optional.

---

## Quick start

```bash
# Python 3.10-3.12 (3.11 tested)
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Local LLM for the minutes (recommended)
ollama pull qwen2.5:7b-instruct        # ~4.7 GB; any instruct model works (set OLLAMA_MODEL)

cp .env.example .env                    # optional settings / cloud keys
streamlit run app.py                    # web app
# or the command line:
python scripts/process_meeting.py meeting.m4a --title "Dept council" --date 2026-12-04 \
    --attendees "Dr. Priya Raman" "Ravi Kumar"
```

Models (Whisper, ECAPA, Silero VAD) download automatically on first use; no tokens needed.

## How it works

```
recording ─► decode (PyAV, 16 kHz mono)
          ─► Silero VAD ............................ where is someone speaking?
          ─► ECAPA embeddings + spectral clustering  who spoke when (SPEAKER_00, 01, …)
          ─► match against enrolled voiceprints .... SPEAKER_01 → "Dr. Priya" / "Guest 2"
          ─► Whisper (faster-whisper) .............. words + timestamps
          ─► word → speaker alignment .............. speaker-attributed transcript
          ─► LLM (JSON schema) ..................... minutes + action items + name suggestions
          ─► due-date resolver (rules + dateparser)  "by next Friday" → 2026-12-11
          ─► SQLite (+ FTS5 search) ................ tracker, history, search
          ─► human review in the app ............... rename speakers, edit items, approve
```

| Stage | Module | Method |
|---|---|---|
| Decoding | `minutesai/audio.py` | PyAV (any container: mp3/m4a/mp4/webm/wav…) |
| Voice activity | `minutesai/audio.py` | Silero neural VAD (threshold 0.25, tuned on AMI dev) |
| Speaker embedding | `minutesai/embeddings.py` | SpeechBrain **ECAPA-TDNN** (VoxCeleb, 192-D); MFCC baseline for comparison |
| Diarization | `minutesai/diarization.py` | 1.5 s windows / 0.75 s hop → **auto-tuned spectral clustering (NME-SC)**, speaker count estimated from the eigengap → centroid refinement → junk-speaker filtering → median smoothing. Optional overlap-aware `pyannote` backend. |
| Identification | `minutesai/speakers.py` | cosine scoring vs enrolled voiceprints, **one-to-one Hungarian assignment**, threshold → else "Guest N" |
| ASR | `minutesai/asr.py` | faster-whisper (`small.en` default), word timestamps, attendee names as prompt, hallucination guard |
| Minutes | `minutesai/minutes.py`, `llm.py` | JSON-schema-constrained LLM; map-reduce for long meetings; rule-based fallback without an LLM |
| Storage / tracking | `minutesai/store.py` | SQLite, FTS5 search, action history (audit trail) |
| Evaluation | `minutesai/metrics.py`, `scripts/evaluate_ami.py` | DER (Hungarian mapping, collar, overlap), WER, ROUGE |

### Who is speaking? (no prior knowledge needed)

1. **Diarization** groups the voices *within* the meeting – it works when everyone is a stranger.
   Speakers appear as *Guest 1, Guest 2, …*.
2. If someone says *"I'm Sarah, project manager"*, the LLM **suggests** naming that speaker Sarah.
3. In **Meetings → Speakers** you can play each speaker's clip and name them. With the person's
   **consent**, their voiceprint is saved.
4. Next meeting, that voice is **recognised automatically** (cosine similarity to stored
   voiceprints, one-to-one assignment so two speakers can never both become the same person;
   unknown voices stay *Guest N*).

Voiceprints are biometric data (DPDP Act 2023): stored only with consent; **People & voices →
Forget voice** deletes them while keeping the person's tasks.

### Noise and overlapping speech

- **Stray noise / unmuted mic:** Silero VAD rejects most non-speech noise; Whisper segments with
  high no-speech probability are dropped; a "speaker" with very little total speech is folded
  into the nearest real speaker instead of becoming a phantom attendee.
- **Overlap:** the default ECAPA diarizer gives one speaker per moment, so the quieter voice in
  overlapped speech is lost (on AMI, overlap is 3–19 % of speech, mostly short backchannels like
  "yeah"). The optional `pyannote` backend is overlap-aware (see `.env.example`).
- **Online meetings** (Teams/Zoom/Meet) can export per-speaker transcripts; for in-room meetings
  record with one central microphone close to the table.

### Languages

English is the supported language. Other languages (Tamil, Hindi, Telugu, Malayalam, …) are
**experimental**: Whisper transcribes Tamil with noticeable spelling errors, and the local 7B LLM
misreads Tamil text, so use a cloud LLM (or a larger local model) for non-English minutes.

## Dataset & evaluation – AMI Meeting Corpus

[AMI](https://groups.inf.ed.ac.uk/ami/corpus/) – ~100 h of real English meetings (4 people,
Edinburgh/IDIAP/TNO) with manual word-level transcripts, speaker turns and **human-written
abstractive summaries including decisions and action items**. We use the *Mix-Headset* audio
(single-channel mixture) and the standard pyannote AMI-diarization-setup splits (dev = tuning,
test = reporting).

```bash
python scripts/download_ami.py --subset test --all          # 16 test meetings, ~600 MB
python scripts/download_ami.py --subset dev --meetings IS1008a ES2011a TS3004a IB4001
python scripts/evaluate_ami.py                              # writes outputs/ami_eval.{md,json}
```

### Results (AMI test set, Apple M4 laptop, no GPU for Whisper)

**Diarization** – 16 meetings (~9 h), collar 0.25 s, overlapped speech scored:

| Speaker embedding | DER | Missed | False alarm | Confusion | DER excl. overlap | Speaker count exact |
|---|---|---|---|---|---|---|
| **ECAPA + spectral (ours)** | **18.0 %** | 15.2 % | 1.0 % | **1.9 %** | **10.4 %** | 12/16 |
| MFCC baseline (classical DSP) | 49.2 % | 15.2 % | 1.0 % | 33.1 % | 45.7 % | 3/16 |

Most remaining error is *missed* speech, largely overlapped speech that a one-speaker-at-a-time
diarizer cannot capture. For reference, pyannote 3.1 reports ~18.8 % on AMI (without collar).

**Speaker recognition across meetings** – voices enrolled from meeting *a* of each series
(14 people), recognised in meetings b/c/d:

- closed-set accuracy (weighted by speaking time): **93.1 %**
- un-enrolled person correctly left as "Guest": **89.4 %** (47 trials)
- cosine score, same person 0.90 vs different people 0.13 → threshold 0.45

**Speech recognition** – Whisper `small.en`, 4 meetings: **WER 26.7 %** (19–25 % on scenario
meetings, 39 % on the overlap-heavy EN2002a), ~0.1× real time.

**Minutes vs AMI human summaries** (ROUGE-1 F1, local qwen2.5-7B): summary 0.26, action items
0.22, decisions 0.06. The action items are generally the right *kind* of task, but the model is
conservative about **decisions** (0 extracted vs 6 in TS3003a). This needs prompt tuning or a
stronger model (see next steps).


## Project layout

```
app.py                     Streamlit app (new meeting, meetings, tracker, search, people, evaluation)
minutesai/                 the library (see table above)
scripts/process_meeting.py CLI: one recording -> minutes + transcript in outputs/
scripts/download_ami.py    fetch AMI audio + references
scripts/evaluate_ami.py    DER / speaker-ID / WER / ROUGE report
tests/                     unit tests (pytest)
legacy/                    first prototype (superseded; see legacy/README.md)
```

## Tests

```bash
pytest -q
```

## Known limitations / next steps

- Overlapped speech is not separated (default diarizer).
- Tamil/Indic support is experimental (see Languages).
- On CPU-only machines Whisper `small.en` runs at ~0.25× real time; use `base.en` for speed or a
  CUDA GPU with `large-v3-turbo` for accuracy.
- Decisions are under-extracted by the local 7B model; try a cloud model or a larger local model
  and re-run `scripts/evaluate_ami.py` to compare.
- Reminder notifications (email/WhatsApp) for due items are not implemented – the tracker shows
  overdue items and exports CSV.
