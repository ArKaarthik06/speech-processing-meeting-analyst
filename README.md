# Speaker-Aware Meeting Transcription & LLM Analysis

A **Speech Processing** course project that identifies meeting speakers from short voice enrollments, performs Voice Activity Detection (VAD) and speaker diarization, transcribes speech with timestamp alignment, computes participation analytics, and generates structured post-meeting summaries with an LLM.

## Pipeline Architecture

1. **Audio Decoding & DSP Preprocessing (`src/audio_utils.py`)**
   - Decodes `.mp4`, `.m4a`, `.mp3`, `.wav` to 16 kHz mono float32 via `PyAV` (`av`) / `soundfile`.
   - Applies DC removal, peak normalization, and first-order pre-emphasis ($y[n] = x[n] - 0.97 x[n-1]$).
   - Adaptive short-time Energy + Zero-Crossing Rate (ZCR) VAD with hangover padding and gap merging.
2. **Speaker Feature Extraction (`src/speaker_features.py`)**
   - **Classical DSP Baseline:** 20 MFCCs + $\Delta$ + $\Delta\Delta$ with Hamming windowing, CMVN, and mean/std pooling.
   - **Deep Speaker Embeddings:** `microsoft/wavlm-base-plus-sv` X-Vectors (512-D L2-normalized).
3. **Dynamic Speaker Enrollment (`src/speaker_db.py`)**
   - Supports $N$ speakers dynamically (`Ark`, `Sasi`, and any newly added speakers) with cosine similarity scoring and an `Unknown` threshold.
4. **Speaker Diarization & DER Evaluation (`src/diarization.py`)**
   - Sliding-window embedding extraction over VAD segments, temporal smoothing, plus unsupervised `AgglomerativeClustering` fallback for un-enrolled speakers.
   - Computes Diarization Error Rate (**DER** = Missed Speech + False Alarm + Speaker Confusion).
5. **ASR & Word-Level Alignment (`src/asr_align.py`)**
   - `faster-whisper` word-timestamped transcription merged with diarization segments by maximum temporal overlap.
6. **Participation Analytics & LLM Summary (`src/analytics.py`, `src/summarizer.py`)**
   - Computes speaking duration, share %, turns, and WPM.
   - Sends speaker-attributed transcript + stats to Groq / OpenAI / Ollama (with an offline extractive fallback).

## Quick Start

```powershell
pip install -r requirements.txt

# 1. Convert samples in "voice samples/", run MFCC vs WavLM benchmark & synthetic meeting demo
python scripts/prepare_and_test.py

# 2. Launch the interactive Streamlit UI
python -m streamlit run app.py
```

### LLM Configuration (`.env`)
Add your OpenRouter API key to the `.env` file in the project root:
- `OPENROUTER_API_KEY=your_key_here`
- `OPENROUTER_MODEL=openai/gpt-4o-mini`

Optional alternative providers: `GROQ_API_KEY`, `OPENAI_API_KEY`, or `OLLAMA_BASE_URL=http://localhost:11434/v1`.
