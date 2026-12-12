"""Central configuration. Values can be overridden via environment variables / `.env`."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# A stale/invalid token in ~/.cache/huggingface makes even *public* model downloads fail
# with 401. Public models (ECAPA, Whisper) don't need a token, so only send one when the
# user explicitly provides HF_TOKEN (needed for the optional gated pyannote backend).
if not os.getenv("HF_TOKEN"):
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DATA_DIR = Path(os.getenv("MINUTESAI_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = Path(os.getenv("MINUTESAI_DB", DATA_DIR / "minutesai.sqlite3"))
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = DATA_DIR / "models"

SAMPLE_RATE = 16000

# ASR
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small.en")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  # auto | cpu | cuda

# Speaker embeddings / identification
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "ecapa")  # ecapa | wavlm | mfcc
# Cosine score above which a meeting speaker is matched to an enrolled voiceprint (ECAPA scale).
SPEAKER_MATCH_THRESHOLD = float(os.getenv("SPEAKER_MATCH_THRESHOLD", "0.45"))

# LLM (minutes generation). Default: local Ollama so meeting content never leaves the machine.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # auto | ollama | openrouter | groq | openai | offline
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")


def ensure_dirs() -> None:
    for d in (DATA_DIR, OUTPUTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

# numpy+Accelerate on macOS emits spurious "divide by zero encountered in matmul" warnings
# for float32 matmuls with finite inputs; silence them so real warnings stay visible.
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message=r".*encountered in matmul")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"speechbrain|torch")
warnings.filterwarnings("ignore", category=UserWarning, module=r"speechbrain")
