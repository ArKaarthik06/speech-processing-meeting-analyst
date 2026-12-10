# `src/` — Core Speech Processing & LLM Pipeline Modules

This folder contains the modular building blocks of the meeting analyzer:

1. [`audio_utils.py`](./audio_utils.py) — Decodes `.mp4`/`.wav`/`.mp3`/`.m4a` to 16 kHz mono WAV (`PyAV`/`soundfile`), applies DC removal, peak normalization, pre-emphasis, and adaptive Energy + ZCR Voice Activity Detection (VAD).
2. [`speaker_features.py`](./speaker_features.py) — Extracts speaker representations: classical DSP **MFCC + $\Delta$ + $\Delta^2$ + CMVN** embeddings and deep **WavLM X-Vectors** (`microsoft/wavlm-base-plus-sv`).
3. [`speaker_db.py`](./speaker_db.py) — Manages scalable $N$-speaker voiceprint enrollment (`enroll_waveform`, `enroll_file`), open-set cosine identification (`identify_waveform`), and `.npz`/`.json` persistence.
4. [`diarization.py`](./diarization.py) — Performs VAD + sliding-window speaker diarization (supervised or `AgglomerativeClustering`), temporal smoothing, and frame-level Diarization Error Rate (`compute_der`) evaluation.
5. [`asr_align.py`](./asr_align.py) — Runs `faster-whisper` word-timestamped ASR and aligns every word to its speaker turn (`align_transcript_with_speakers`, `format_transcript`).
6. [`analytics.py`](./analytics.py) — Computes per-speaker duration, share %, turn counts, word counts, and speaking rate (WPM).
7. [`summarizer.py`](./summarizer.py) — Prompts OpenRouter (`openrouter.OpenRouter`), Groq, OpenAI, or Ollama (with an offline fallback) to produce a structured JSON summary, key topics, decisions, and action items.
