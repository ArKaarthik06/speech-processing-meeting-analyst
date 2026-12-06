"""
scripts/transcribe_podcast.py — Long-Audio (1-Hour) GPU/CPU Podcast Diarization, ASR & Summary
==============================================================================================

Functions Defined in This File:
- `diarize_asr_segments(audio, asr_segments, sr=16000, method="wavlm", ...)`: Extracts one speaker embedding per Whisper speech segment and clusters speakers via cosine AgglomerativeClustering.
- `build_markdown_summary(audio_name, duration_sec, device_info, analytics, summary_res)`: Formats a clean Markdown summary report.
- `main()`: Orchestrates decoding, GPU/CPU Whisper transcription, segment-level clustering, alignment, analytics, chunked LLM summary, and output saving.

Key Project Modules Used:
- `src.audio_utils`, `src.asr_align`, `src.diarization`, `src.speaker_features`, `src.analytics`, `src.summarizer`.

Step-by-Step Execution Flow:
1. Audio Decoding (`load_audio`):
   - Decode `voice samples/podcast voice.mp3` to 16 kHz mono float32 via PyAV.
2. GPU/CPU Whisper ASR (`transcribe_segments` with `vad_filter=True`):
   - Automatically use NVIDIA CUDA (`float16`) if available, otherwise fall back to CPU (`int8`).
   - Produce both utterance segments and word-level timestamps.
3. Scalable Segment-Level Speaker Diarization (`diarize_asr_segments`):
   - Extract speaker embeddings per Whisper speech segment (using `wavlm` or `mfcc`), skipping sub-0.4s fragments.
   - Cluster segments into `Speaker_1`, `Speaker_2`, ... via cosine-distance `AgglomerativeClustering`
     (and assign very short fragments to the nearest cluster centroid).
4. Word Alignment, Analytics & Chunked LLM Summarization:
   - Align word timestamps to speaker segments (`align_transcript_with_speakers`), compute speaking analytics,
     and run chunked map-reduce summarization (`summarize_meeting`).
5. Save Outputs to `outputs/`:
   - `outputs/podcast_transcript.txt`
   - `outputs/podcast_summary.md`
   - `outputs/podcast_report.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import compute_speaker_analytics
from src.asr_align import (
    ASRSegment,
    align_transcript_with_speakers,
    format_transcript,
    get_whisper_device_info,
    transcribe_segments,
)
from src.audio_utils import TARGET_SR, load_audio
from src.diarization import DiarizedSegment
from src.speaker_features import (
    EmbeddingMethod,
    cosine_similarity,
    extract_speaker_embedding,
    l2_normalize,
)
from src.summarizer import summarize_meeting


def diarize_asr_segments(
    audio: np.ndarray,
    asr_segments: List[ASRSegment],
    sr: int = TARGET_SR,
    method: EmbeddingMethod = "wavlm",
    num_speakers: Optional[int] = None,
    distance_threshold: float = 0.45,
) -> List[DiarizedSegment]:
    """Cluster Whisper speech segments into speakers using cosine AgglomerativeClustering."""
    if not asr_segments:
        return []

    embs: List[np.ndarray] = []
    valid_indices: List[int] = []
    t0 = time.time()

    for idx, seg in enumerate(asr_segments):
        dur = seg.end_sec - seg.start_sec
        if dur < 0.45:
            continue
        s_idx = max(0, int(seg.start_sec * sr))
        e_idx = min(len(audio), int(seg.end_sec * sr))
        if e_idx - s_idx < int(0.35 * sr):
            continue
        # Cap individual embedding extraction at first 8s of segment for speed
        cap_idx = min(e_idx, s_idx + int(8.0 * sr))
        emb = extract_speaker_embedding(audio[s_idx:cap_idx], sr=sr, method=method)
        embs.append(emb)
        valid_indices.append(idx)
        if len(valid_indices) % 50 == 0:
            print(f"  Embedded {len(valid_indices)}/{len(asr_segments)} segments ({time.time()-t0:.1f}s)...", flush=True)

    if not embs:
        return [
            DiarizedSegment(round(s.start_sec, 3), round(s.end_sec, 3), "Speaker_1", 1.0)
            for s in asr_segments
        ]

    emb_mat = np.stack(embs, axis=0)
    if len(emb_mat) == 1:
        cluster_ids = np.array([0])
    elif num_speakers is not None and num_speakers >= 1:
        clustering = AgglomerativeClustering(
            n_clusters=min(num_speakers, len(emb_mat)),
            metric="cosine",
            linkage="average",
        )
        cluster_ids = clustering.fit_predict(emb_mat)
    else:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage="average",
        )
        cluster_ids = clustering.fit_predict(emb_mat)

    # Order speakers by first appearance in the recording
    first_order: dict[int, int] = {}
    for cid in cluster_ids:
        c_int = int(cid)
        if c_int not in first_order:
            first_order[c_int] = len(first_order) + 1

    centroids = {}
    for cid in first_order:
        mask = cluster_ids == cid
        centroids[f"Speaker_{first_order[cid]}"] = l2_normalize(np.mean(emb_mat[mask], axis=0))

    seg_speakers: dict[int, tuple[str, float]] = {}
    for list_pos, seg_idx in enumerate(valid_indices):
        spk = f"Speaker_{first_order[int(cluster_ids[list_pos])]}"
        conf = cosine_similarity(emb_mat[list_pos], centroids[spk])
        seg_speakers[seg_idx] = (spk, round(conf, 4))

    diarized: List[DiarizedSegment] = []
    last_spk = "Speaker_1"
    for idx, seg in enumerate(asr_segments):
        if idx in seg_speakers:
            spk, conf = seg_speakers[idx]
            last_spk = spk
        else:
            spk, conf = last_spk, 0.5
        if diarized and diarized[-1].speaker == spk and (seg.start_sec - diarized[-1].end_sec) <= 0.4:
            diarized[-1].end_sec = round(seg.end_sec, 3)
        else:
            diarized.append(
                DiarizedSegment(
                    start_sec=round(seg.start_sec, 3),
                    end_sec=round(seg.end_sec, 3),
                    speaker=spk,
                    confidence=conf,
                )
            )
    return diarized


def build_markdown_summary(
    audio_name: str,
    duration_sec: float,
    device_info: str,
    analytics: dict,
    summary_res: dict,
) -> str:
    """Format meeting/podcast summary and analytics as clean Markdown."""
    analysis = summary_res.get("analysis", {})
    lines = [
        f"# Podcast / Meeting Summary — `{audio_name}`",
        "",
        f"- **Audio Duration:** {duration_sec/60:.2f} min ({duration_sec:.1f} s)",
        f"- **ASR Engine:** Faster-Whisper (`{device_info}`)",
        f"- **LLM Provider:** `{summary_res.get('provider', 'unknown')}`",
    ]
    if summary_res.get("chunks_processed"):
        lines.append(f"- **Chunks Summarized:** {summary_res['chunks_processed']}")
    if summary_res.get("warning"):
        lines.append(f"- **Note:** {summary_res['warning']}")

    lines.extend([
        "",
        "## Executive Summary",
        analysis.get("executive_summary", "(No summary generated)"),
        "",
        "## Key Topics",
    ])
    for topic in analysis.get("key_topics") or []:
        lines.append(f"- {topic}")

    decisions = analysis.get("decisions") or []
    if decisions:
        lines.extend(["", "## Decisions / Takeaways"])
        for dec in decisions:
            lines.append(f"- {dec}")

    actions = analysis.get("action_items") or []
    if actions:
        lines.extend(["", "## Action Items"])
        for item in actions:
            if isinstance(item, dict):
                lines.append(f"- **{item.get('owner', 'Speaker')}:** {item.get('task', '')}")
            else:
                lines.append(f"- {item}")

    if analysis.get("meeting_dynamics"):
        lines.extend(["", "## Speaker Dynamics", analysis["meeting_dynamics"]])

    lines.extend(["", "## Speaking Participation Analytics", "```json", json.dumps(analytics, indent=2), "```"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe and summarize podcast audio.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "voice samples" / "podcast voice.mp3",
    )
    parser.add_argument("--whisper-model", default="base", choices=["tiny", "base", "small"])
    parser.add_argument("--embed", default="wavlm", choices=["wavlm", "mfcc"])
    parser.add_argument("--num-speakers", type=int, default=None)
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print(f"=== 1. Decoding {args.input.name} ===", flush=True)
    audio, sr = load_audio(args.input, target_sr=TARGET_SR)
    duration_sec = len(audio) / sr
    print(f"Decoded {duration_sec/60:.2f} min ({duration_sec:.1f}s) in {time.time()-t_start:.1f}s", flush=True)

    t_asr = time.time()
    device_info = get_whisper_device_info(args.whisper_model)
    print(f"\n=== 2. Transcribing with Faster-Whisper ({args.whisper_model} on {device_info}) ===", flush=True)
    asr_segments, words, raw_text = transcribe_segments(
        audio, sr=sr, model_size=args.whisper_model, language="en", vad_filter=True
    )
    print(
        f"Transcribed {len(asr_segments)} segments, {len(words)} words in {time.time()-t_asr:.1f}s",
        flush=True,
    )

    t_dia = time.time()
    print(f"\n=== 3. Segment-Level Speaker Diarization ({args.embed.upper()}) ===", flush=True)
    diarized = diarize_asr_segments(
        audio,
        asr_segments,
        sr=sr,
        method=args.embed,
        num_speakers=args.num_speakers,
        distance_threshold=0.35 if args.embed == "wavlm" else 0.01,
    )
    turns = align_transcript_with_speakers(words, diarized)
    transcript_str = format_transcript(turns)
    analytics = compute_speaker_analytics(diarized, turns)
    print(f"Identified {len(analytics)} speaker cluster(s) in {time.time()-t_dia:.1f}s", flush=True)

    t_sum = time.time()
    print("\n=== 4. Generating Summary & Analysis ===", flush=True)
    summary_res = summarize_meeting(transcript_str, analytics, provider="auto")
    print(f"Summary generated via {summary_res['provider']} in {time.time()-t_sum:.1f}s", flush=True)

    transcript_path = out_dir / "podcast_transcript.txt"
    summary_path = out_dir / "podcast_summary.md"
    report_path = out_dir / "podcast_report.json"

    transcript_path.write_text(transcript_str, encoding="utf-8")
    summary_md = build_markdown_summary(args.input.name, duration_sec, device_info, analytics, summary_res)
    summary_path.write_text(summary_md, encoding="utf-8")

    report_payload = {
        "source_file": str(args.input),
        "duration_sec": round(duration_sec, 2),
        "whisper_model": args.whisper_model,
        "whisper_device": device_info,
        "embedding_method": args.embed,
        "total_time_sec": round(time.time() - t_start, 2),
        "analytics": analytics,
        "summary": summary_res,
        "turns": [asdict(t) for t in turns],
    }
    report_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone in {time.time()-t_start:.1f}s!")
    print(f"  Transcript -> {transcript_path}")
    print(f"  Summary    -> {summary_path}")
    print(f"  JSON       -> {report_path}")


if __name__ == "__main__":
    main()
