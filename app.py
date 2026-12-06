"""
app.py — Interactive Streamlit Dashboard for Speaker-Aware Meeting Transcription & Analysis
===========================================================================================

UI Tabs & Key Functions Used:
- Sidebar Controls: Select embedding backend (`mfcc` vs. `wavlm`), Whisper size, similarity threshold, and LLM provider;
  displays all currently enrolled speakers from `data/speaker_db/`.
- Tab 1 (`Analyze Meeting`): Upload a meeting recording (or select `synthetic_2spk_meeting.wav`), run `load_audio`,
  `diarize_audio`, `transcribe_audio`, `align_transcript_with_speakers`, `compute_speaker_analytics`, and `summarize_meeting`.
  Renders an audio player, Matplotlib (`Agg` backend) waveform + color-coded speaker timeline, transcript, analytics, and LLM summary.
- Tab 2 (`Enroll New Speaker`): Upload a 5–15 s sample for any new participant (`SpeakerDatabase.enroll_file`) and save
  both `mfcc` and `wavlm` voiceprints so the system scales from 2 to N speakers with zero code changes.
- Tab 3 (`Course Evaluation Report`): Displays saved MFCC vs. WavLM benchmark metrics from `outputs/demo_report.json`.

Step-by-Step Execution Flow:
1. Load persisted `SpeakerDatabase` for the selected embedding model (`mfcc` or `wavlm`).
2. When "Run Speech Pipeline" is clicked, decode the meeting audio to 16 kHz mono WAV.
3. Run VAD + sliding-window speaker diarization matched against enrolled voiceprints.
4. Run Faster-Whisper word-level ASR and align every word to its speaker turn.
5. Compute speaking duration/share/WPM analytics, invoke the LLM summarizer, cache results in `st.session_state`, and render UI.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.speaker_db import SpeakerDatabase

DB_DIR = PROJECT_ROOT / "data" / "speaker_db"
SYNTHETIC_MEETING = PROJECT_ROOT / "data" / "meetings" / "synthetic_2spk_meeting.wav"

st.set_page_config(page_title="Speech Meeting Analyzer", layout="wide")
st.title("Speaker-Aware Meeting Transcription & Analysis")
st.caption(
    "Speech Processing Course Project — VAD, MFCC / WavLM Speaker ID, Diarization, ASR Alignment & LLM Summary"
)


def _render_waveform(audio: np.ndarray, sr: int, diarized: list) -> None:
    """Plot meeting waveform overlaid with speaker-colored diarization intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 2.6))
    times = np.arange(len(audio)) / sr
    ax.plot(times, audio, color="#64748b", linewidth=0.5, alpha=0.75)
    palette = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#dc2626", "#0891b2"]
    speakers = sorted({d.speaker for d in diarized})
    spk_colors = {s: palette[i % len(palette)] for i, s in enumerate(speakers)}
    seen = set()
    for seg in diarized:
        lbl = seg.speaker if seg.speaker not in seen else None
        seen.add(seg.speaker)
        ax.axvspan(seg.start_sec, seg.end_sec, color=spk_colors[seg.speaker], alpha=0.28, label=lbl)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform with Speaker Diarization Timeline")
    if seen:
        ax.legend(loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_summary(summary_res: dict) -> None:
    """Render structured LLM meeting analysis cleanly."""
    if summary_res.get("warning"):
        st.warning(summary_res["warning"])
    analysis = summary_res.get("analysis", {})
    if analysis.get("executive_summary"):
        st.markdown("**Executive Summary**")
        st.write(analysis["executive_summary"])
    topics = analysis.get("key_topics") or []
    if topics:
        st.markdown("**Key Topics**")
        for topic in topics:
            st.write(f"- {topic}")
    decisions = analysis.get("decisions") or []
    if decisions:
        st.markdown("**Decisions**")
        for dec in decisions:
            st.write(f"- {dec}")
    actions = analysis.get("action_items") or []
    if actions:
        st.markdown("**Action Items**")
        for item in actions:
            if isinstance(item, dict):
                st.write(f"- **{item.get('owner', 'Unassigned')}:** {item.get('task', '')}")
            else:
                st.write(f"- {item}")
    if analysis.get("meeting_dynamics"):
        st.markdown("**Meeting Dynamics**")
        st.write(analysis["meeting_dynamics"])
    with st.expander("Raw Summary JSON"):
        st.json(analysis)


with st.sidebar:
    st.header("Configuration")
    method = st.selectbox(
        "Speaker Embedding Model",
        ["mfcc", "wavlm"],
        index=0,
        format_func=lambda m: "MFCC + CMVN (Fast DSP)" if m == "mfcc" else "WavLM X-Vector (Deep Neural)",
    )
    whisper_size = st.selectbox("Whisper Model Size", ["tiny", "base", "small"], index=1)
    default_thresh = 0.15 if method == "mfcc" else 0.25
    sim_threshold = st.slider(
        "Speaker ID Similarity Threshold",
        0.0,
        0.8,
        default_thresh,
        0.05,
        key=f"thresh_{method}",
    )
    llm_provider = st.selectbox(
        "LLM Provider",
        ["auto", "openrouter", "groq", "openai", "ollama", "local_fallback"],
        index=0,
    )

    db = SpeakerDatabase.load(DB_DIR, method=method)
    st.subheader(f"Enrolled Speakers ({len(db.speakers)})")
    if db.speakers:
        for spk in db.speakers:
            meta = db.metadata.get(spk, {})
            st.write(f"- **{spk}** ({meta.get('voiced_duration_sec', '?')}s voiced)")
    else:
        st.info("No speakers enrolled yet. Enroll below or run `scripts/prepare_and_test.py`.")

tab_meeting, tab_enroll, tab_eval = st.tabs(
    ["Analyze Meeting", "Enroll New Speaker", "Course Evaluation Report"]
)

with tab_enroll:
    st.subheader("Enroll a New Speaker (Scales to N Speakers)")
    new_name = st.text_input("Speaker Name", placeholder="e.g., Rahul")
    voice_file = st.file_uploader(
        "Upload 5-15s Voice Sample (.wav, .mp4, .mp3, .m4a)",
        type=["wav", "mp4", "mp3", "m4a", "ogg", "flac"],
    )
    if st.button("Enroll Speaker", disabled=not (new_name.strip() and voice_file)):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(voice_file.name).suffix) as tmp:
                tmp.write(voice_file.read())
                tmp_path = Path(tmp.name)
            with st.spinner(f"Extracting MFCC & WavLM voiceprints for {new_name.strip()}..."):
                for m in ("mfcc", "wavlm"):
                    m_db = SpeakerDatabase.load(DB_DIR, method=m)
                    m_db.enroll_file(new_name.strip(), tmp_path)
                    m_db.save(DB_DIR)
            st.success(f"Enrolled **{new_name.strip()}**! Reloading speaker list...")
            st.rerun()
        except Exception as exc:
            st.error(f"Enrollment failed: {exc}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

with tab_meeting:
    st.subheader("Upload or Select Meeting Audio")
    col1, col2 = st.columns([2, 1])
    with col1:
        meeting_upload = st.file_uploader(
            "Upload Meeting Recording (.wav, .mp4, .mp3, .m4a)",
            type=["wav", "mp4", "mp3", "m4a", "ogg", "flac"],
        )
    with col2:
        use_demo = st.checkbox(
            "Use Synthetic 2-Speaker Demo",
            value=SYNTHETIC_MEETING.exists() and meeting_upload is None,
            disabled=not SYNTHETIC_MEETING.exists(),
        )

    if st.button("Run Speech Pipeline", type="primary"):
        tmp_audio_path = None
        audio_path = None
        audio_bytes = None
        try:
            if meeting_upload is not None:
                audio_bytes = meeting_upload.getvalue()
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=Path(meeting_upload.name).suffix
                ) as tmp:
                    tmp.write(audio_bytes)
                    tmp_audio_path = Path(tmp.name)
                audio_path = tmp_audio_path
                audio_format = Path(meeting_upload.name).suffix.lstrip(".").lower() or "wav"
            elif use_demo and SYNTHETIC_MEETING.exists():
                audio_path = SYNTHETIC_MEETING
                audio_bytes = SYNTHETIC_MEETING.read_bytes()
                audio_format = "wav"

            if audio_path is None:
                st.warning("Please upload a meeting recording or generate the synthetic demo first.")
            else:
                from src.analytics import compute_speaker_analytics
                from src.asr_align import align_transcript_with_speakers, format_transcript, transcribe_audio
                from src.audio_utils import TARGET_SR, load_audio
                from src.diarization import diarize_audio
                from src.summarizer import summarize_meeting

                with st.spinner("Decoding audio, running VAD & diarization..."):
                    audio, sr = load_audio(audio_path, target_sr=TARGET_SR)
                    diarized = diarize_audio(
                        audio,
                        sr=sr,
                        speaker_db=db if db.speakers else None,
                        method=method,
                        window_sec=1.2,
                        hop_sec=0.35,
                        similarity_threshold=sim_threshold,
                    )

                with st.spinner("Transcribing with Faster-Whisper & aligning speakers..."):
                    words, _ = transcribe_audio(audio, sr=sr, model_size=whisper_size)
                    turns = align_transcript_with_speakers(words, diarized)
                    transcript_str = format_transcript(turns)
                    analytics = compute_speaker_analytics(diarized, turns)

                with st.spinner("Generating meeting summary & analysis..."):
                    summary_res = summarize_meeting(transcript_str, analytics, provider=llm_provider)

                st.session_state["last_result"] = {
                    "audio_bytes": audio_bytes,
                    "audio_format": f"audio/{audio_format}",
                    "audio": audio,
                    "sr": sr,
                    "diarized": diarized,
                    "transcript_str": transcript_str,
                    "analytics": analytics,
                    "summary_res": summary_res,
                }
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")
        finally:
            if tmp_audio_path is not None:
                tmp_audio_path.unlink(missing_ok=True)

    result = st.session_state.get("last_result")
    if result:
        st.audio(result["audio_bytes"], format=result["audio_format"])
        _render_waveform(result["audio"], result["sr"], result["diarized"])

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Speaker-Attributed Transcript")
            st.text_area(
                "Transcript",
                result["transcript_str"] or "(No speech detected)",
                height=240,
            )
            st.download_button(
                "Download Transcript (.txt)",
                data=result["transcript_str"] or "",
                file_name="meeting_transcript.txt",
                mime="text/plain",
            )
            st.markdown("### Speaking Participation Analytics")
            st.json(result["analytics"])
        with c2:
            st.markdown(f"### Meeting Summary & Analysis (`{result['summary_res']['provider']}`)")
            _render_summary(result["summary_res"])
            export_payload = {
                "transcript": result["transcript_str"],
                "analytics": result["analytics"],
                "summary": result["summary_res"]["analysis"],
            }
            st.download_button(
                "Download Analysis (.json)",
                data=json.dumps(export_payload, indent=2),
                file_name="meeting_analysis.json",
                mime="application/json",
            )

with tab_eval:
    report_path = PROJECT_ROOT / "outputs" / "demo_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.subheader("MFCC Classical Baseline vs. WavLM X-Vector")
        eval_data = report.get("evaluation", {})
        cols = st.columns(len(eval_data) or 1)
        for idx, (m_name, m_stats) in enumerate(eval_data.items()):
            with cols[idx]:
                der_pct = round(m_stats.get("der", {}).get("der", 0.0) * 100, 2)
                acc_pct = round(m_stats.get("clip_accuracy", 0.0) * 100, 1)
                st.metric(
                    label=f"{m_name.upper()} Diarization Error Rate (DER)",
                    value=f"{der_pct}%",
                    delta=f"Unseen Clip Acc: {acc_pct}%",
                )
        st.json(eval_data)
        st.subheader("Voice Sample Metadata")
        st.json(report.get("samples", {}))
    else:
        st.info("Run `python scripts/prepare_and_test.py` to generate the benchmark evaluation report.")
