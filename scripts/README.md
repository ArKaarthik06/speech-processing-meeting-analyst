# `scripts/` — Data Preparation, Synthetic Meeting & Benchmark Scripts

1. [`prepare_and_test.py`](./prepare_and_test.py) — End-to-end validation script for the project:
   - **Step 1:** Decodes all voice samples in `../voice samples/` (`ark voice.mp4`, `sasi voice.mp4`) to 16 kHz mono WAV and splits voiced speech 50/50 into disjoint enrollment (`data/enroll_splits/`) and unseen test (`data/test_splits/`) clips.
   - **Step 2:** Builds and saves the full-sample `SpeakerDatabase` (`data/speaker_db/`) for both `mfcc` and `wavlm`.
   - **Step 3:** Interleaves the unseen test splits with 0.6 s pauses to create `data/meetings/synthetic_2spk_meeting.wav` and exact ground truth (`synthetic_2spk_ground_truth.json`).
   - **Step 4:** Benchmarks **MFCC** vs. **WavLM X-Vector** on Unseen Clip Accuracy and Diarization Error Rate (DER).
   - **Step 5:** Runs `faster-whisper` transcription, speaker alignment, participation analytics, and summarization, saving the report to `outputs/demo_report.json`.
2. [`transcribe_podcast.py`](./transcribe_podcast.py) — Long-audio (1-hour) GPU/CPU runner for `voice samples/podcast voice.mp3`:
   - Uses Faster-Whisper on NVIDIA CUDA (`float16`) when available (with CPU `int8` fallback), segment-level speaker clustering (`AgglomerativeClustering`), and chunked LLM summarization, saving `outputs/podcast_transcript.txt`, `outputs/podcast_summary.md`, and `outputs/podcast_report.json`.
