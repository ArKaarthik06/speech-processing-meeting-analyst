"""
scripts/prepare_and_test.py — End-to-End Voice Sample Preparation, Synthetic Meeting & Benchmark
================================================================================================

Functions Defined in This File:
- `speaker_name_from_filename(path)`: Normalizes filenames like `ark voice.mp4` -> `"Ark"`.
- `build_synthetic_meeting(test_clips, sr=16000, pause_sec=0.6)`: Interleaves unseen test splits into a multi-turn meeting with ground truth.
- `main()`: Orchestrates decoding, VAD splitting, DB enrollment, MFCC vs. WavLM evaluation, ASR alignment, and summarization.

Key Project Modules Used:
- `src.audio_utils`, `src.speaker_db`, `src.diarization`, `src.asr_align`, `src.analytics`, `src.summarizer`.

Step-by-Step Execution Flow:
1. Decode & VAD Inspection:
   - Read all audio/video files in `voice samples/` (`ark voice.mp4`, `sasi voice.mp4`, etc.) as 16 kHz mono WAV.
   - Run Energy+ZCR VAD (`detect_speech_segments`), extract voiced speech, and split 50/50 into disjoint
     `data/enroll_splits/` and `data/test_splits/` to prevent train/test leakage.
2. Full-Sample Enrollment DB:
   - Enroll full voiced clips into `data/speaker_db/` for both `mfcc` and `wavlm` (ready for real meetings in `app.py`).
3. Synthetic Meeting Generation:
   - Interleave unseen `test_splits` with 0.6 s silence gaps into `data/meetings/synthetic_2spk_meeting.wav`
     and save exact ground-truth intervals (`synthetic_2spk_ground_truth.json`).
4. Classical vs. Deep Evaluation:
   - Enroll only `enroll_splits` and test on unseen `test_splits` + the synthetic meeting.
   - Report Unseen Clip Accuracy and Diarization Error Rate (DER) for both `MFCC` and `WavLM`.
5. ASR, Analytics & Summarization:
   - Transcribe individual samples + the synthetic meeting via `faster-whisper`, align words to WavLM speaker segments,
     compute speaker analytics, generate meeting summary, and write everything to `outputs/demo_report.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import compute_speaker_analytics
from src.asr_align import align_transcript_with_speakers, format_transcript, transcribe_audio
from src.audio_utils import (
    TARGET_SR,
    detect_speech_segments,
    extract_voiced_audio,
    load_audio,
    save_wav,
)
from src.diarization import DiarizedSegment, compute_der, diarize_audio
from src.speaker_db import SpeakerDatabase
from src.summarizer import summarize_meeting


def speaker_name_from_filename(path: Path) -> str:
    stem = path.stem.strip()
    for suffix in ("_voice", " voice", "-voice"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)].strip()
    return stem.replace("_", " ").strip().title()


def build_synthetic_meeting(
    test_clips: Dict[str, np.ndarray],
    sr: int = TARGET_SR,
    pause_sec: float = 0.6,
) -> Tuple[np.ndarray, List[DiarizedSegment]]:
    """Interleave unseen test halves of N speakers into a multi-turn meeting with ground truth."""
    speakers = sorted(test_clips.keys())
    chunks_per_spk = {}
    for spk in speakers:
        clip = test_clips[spk]
        mid = len(clip) // 2
        chunks_per_spk[spk] = [clip[:mid], clip[mid:]]

    pause = np.zeros(int(pause_sec * sr), dtype=np.float32)
    timeline: List[np.ndarray] = [pause]
    gt_segments: List[DiarizedSegment] = []
    cur_t = pause_sec

    # Interleave 2 turns per speaker: Spk1_1, Spk2_1, Spk1_2, Spk2_2, ...
    for turn_idx in range(2):
        for spk in speakers:
            seg_audio = chunks_per_spk[spk][turn_idx]
            dur = len(seg_audio) / sr
            timeline.append(seg_audio)
            gt_segments.append(
                DiarizedSegment(
                    start_sec=round(cur_t, 3),
                    end_sec=round(cur_t + dur, 3),
                    speaker=spk,
                    confidence=1.0,
                )
            )
            cur_t += dur
            timeline.append(pause)
            cur_t += pause_sec

    meeting_audio = np.concatenate(timeline).astype(np.float32)
    return meeting_audio, gt_segments


def main() -> None:
    samples_dir = PROJECT_ROOT / "voice samples"
    data_dir = PROJECT_ROOT / "data"
    processed_dir = data_dir / "processed_samples"
    enroll_dir = data_dir / "enroll_splits"
    test_dir = data_dir / "test_splits"
    meetings_dir = data_dir / "meetings"
    db_dir = data_dir / "speaker_db"
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    sample_files = sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".wav", ".m4a", ".mp3", ".flac", ".ogg"}
    )
    if not sample_files:
        raise RuntimeError(f"No audio/video files found in {samples_dir}")

    print("=== 1. Decoding & Inspecting Voice Samples ===")
    full_audio: Dict[str, np.ndarray] = {}
    enroll_clips: Dict[str, np.ndarray] = {}
    test_clips: Dict[str, np.ndarray] = {}
    sample_info: Dict[str, dict] = {}

    for fpath in sample_files:
        spk = speaker_name_from_filename(fpath)
        audio, sr = load_audio(fpath, target_sr=TARGET_SR)
        segs = detect_speech_segments(audio, sr=sr)
        voiced = extract_voiced_audio(audio, sr=sr, segments=segs)
        save_wav(processed_dir / f"{spk}.wav", audio, sr=sr)

        # Disjoint 50/50 split on voiced speech for leak-free evaluation
        mid = len(voiced) // 2
        enroll_part = voiced[:mid]
        test_part = voiced[mid:]
        save_wav(enroll_dir / f"{spk}_enroll.wav", enroll_part, sr=sr)
        save_wav(test_dir / f"{spk}_test.wav", test_part, sr=sr)

        full_audio[spk] = audio
        enroll_clips[spk] = enroll_part
        test_clips[spk] = test_part
        sample_info[spk] = {
            "source_file": fpath.name,
            "raw_duration_sec": round(len(audio) / sr, 2),
            "voiced_duration_sec": round(len(voiced) / sr, 2),
            "vad_segments": [(round(s.start_sec, 2), round(s.end_sec, 2)) for s in segs],
            "enroll_split_sec": round(len(enroll_part) / sr, 2),
            "test_split_sec": round(len(test_part) / sr, 2),
        }
        print(
            f"  {spk}: raw={sample_info[spk]['raw_duration_sec']}s, "
            f"voiced={sample_info[spk]['voiced_duration_sec']}s, "
            f"VAD segments={len(segs)}"
        )

    print("\n=== 2. Building Full-Sample Speaker DB (for Real Meetings) ===")
    for method in ("mfcc", "wavlm"):
        full_db = SpeakerDatabase(method=method)
        for spk, audio in full_audio.items():
            full_db.enroll_waveform(spk, audio, sr=TARGET_SR, source_file=sample_info[spk]["source_file"])
        full_db.save(db_dir)
        print(f"  Saved full {method.upper()} DB -> {db_dir}")

    print("\n=== 3. Generating Synthetic 2-Speaker Meeting (Unseen Test Splits) ===")
    meeting_audio, gt_segments = build_synthetic_meeting(test_clips, sr=TARGET_SR, pause_sec=0.6)
    meeting_wav = save_wav(meetings_dir / "synthetic_2spk_meeting.wav", meeting_audio, sr=TARGET_SR)
    gt_path = meetings_dir / "synthetic_2spk_ground_truth.json"
    gt_path.write_text(
        json.dumps([s.__dict__ for s in gt_segments], indent=2),
        encoding="utf-8",
    )
    print(f"  Saved synthetic meeting ({len(meeting_audio) / TARGET_SR:.2f}s) -> {meeting_wav}")
    for s in gt_segments:
        print(f"    GT [{s.start_sec:05.2f}s - {s.end_sec:05.2f}s] {s.speaker}")

    print("\n=== 4. Comparing Classical MFCC vs. Deep WavLM X-Vector ===")
    eval_summary: Dict[str, dict] = {}
    best_diarized: List[DiarizedSegment] = []
    best_der = float("inf")
    best_method = "wavlm"

    for method in ("mfcc", "wavlm"):
        split_db = SpeakerDatabase(method=method)
        for spk, clip in enroll_clips.items():
            split_db.enroll_waveform(spk, clip, sr=TARGET_SR, use_vad=False)

        # Clip-level identification on unseen test halves
        correct = 0
        clip_preds = {}
        for true_spk, test_clip in test_clips.items():
            res = split_db.identify_waveform(test_clip, sr=TARGET_SR, threshold=-1.0, use_vad=False)
            if res.speaker == true_spk:
                correct += 1
            clip_preds[true_spk] = {
                "predicted": res.speaker,
                "score": round(res.score, 4),
                "all_scores": {k: round(v, 4) for k, v in res.all_scores.items()},
            }
        clip_acc = correct / len(test_clips)

        # Diarization on synthetic meeting
        thresh = 0.25 if method == "wavlm" else 0.15
        hyp_segments = diarize_audio(
            meeting_audio,
            sr=TARGET_SR,
            speaker_db=split_db,
            method=method,
            window_sec=1.2,
            hop_sec=0.35,
            similarity_threshold=thresh,
            mode="supervised",
        )
        der_report = compute_der(gt_segments, hyp_segments, grid_sec=0.01, collar_sec=0.1)
        eval_summary[method] = {
            "clip_accuracy": round(clip_acc, 4),
            "clip_predictions": clip_preds,
            "der": der_report.__dict__,
            "diarized_segments": [s.__dict__ for s in hyp_segments],
        }
        print(
            f"  [{method.upper()}] Unseen Clip Acc={clip_acc*100:.1f}% | "
            f"DER={der_report.der*100:.2f}% "
            f"(Miss={der_report.missed_speech*100:.2f}%, FA={der_report.false_alarm*100:.2f}%, "
            f"Conf={der_report.speaker_confusion*100:.2f}%)"
        )
        if der_report.der < best_der:
            best_der = der_report.der
            best_diarized = hyp_segments
            best_method = method

    print(f"\n  Selected best diarization model for transcript alignment: {best_method.upper()} (DER={best_der*100:.2f}%)")

    print("\n=== 5. Transcribing Original Samples & Synthetic Meeting (Faster-Whisper) ===")
    sample_transcripts = {}
    for spk, audio in full_audio.items():
        _, text = transcribe_audio(audio, sr=TARGET_SR, model_size="base")
        sample_transcripts[spk] = text
        print(f"  [{spk} raw sample]: {text}")

    words, raw_meeting_text = transcribe_audio(meeting_audio, sr=TARGET_SR, model_size="base")
    turns = align_transcript_with_speakers(words, best_diarized)
    transcript_str = format_transcript(turns)
    print("\n  --- Diarized Meeting Transcript ---")
    print(transcript_str if transcript_str else "  (No words transcribed)")

    print("\n=== 6. Analytics & Summarization ===")
    analytics = compute_speaker_analytics(best_diarized, turns)
    summary_res = summarize_meeting(transcript_str, analytics, provider="auto")
    print(f"  Analytics: {json.dumps(analytics, indent=2)}")
    print(f"  Summary ({summary_res['provider']}): {json.dumps(summary_res['analysis'], indent=2)}")

    report = {
        "samples": sample_info,
        "sample_transcripts": sample_transcripts,
        "ground_truth_segments": [s.__dict__ for s in gt_segments],
        "evaluation": eval_summary,
        "meeting_transcript": [t.__dict__ for t in turns],
        "formatted_transcript": transcript_str,
        "analytics": analytics,
        "summary": summary_res,
    }
    report_path = outputs_dir / "demo_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report -> {report_path}")


if __name__ == "__main__":
    main()
