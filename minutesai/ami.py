"""AMI Meeting Corpus: download + parse references for evaluation.

AMI (https://groups.inf.ed.ac.uk/ami/corpus/) is ~100 h of real English meetings
recorded at Edinburgh, IDIAP and TNO. We use:

* ``<meeting>.Mix-Headset.wav`` - all headset mics mixed to one channel; the
  closest stand-in for a single "meeting recording".
* ``ami_public_manual_1.6.2.zip`` - manual word-level transcripts (for WER) and
  hand-written abstractive summaries with *abstract / decisions / actions /
  problems* sections (for minutes evaluation; scenario meetings only).
* pyannote's AMI-diarization-setup RTTMs (``only_words`` flavour) - the de-facto
  standard diarization reference + official train/dev/test meeting lists.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from minutesai.config import DATA_DIR

AMI_DIR = DATA_DIR / "ami"
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"
ANNOT_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
SETUP_URL = "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main"
SUBSETS = ("train", "dev", "test")


@dataclass
class RefSegment:
    start: float
    end: float
    speaker: str


@dataclass
class AmiSummary:
    abstract: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    actions: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)


def _fetch(url: str, dest: Path, quiet: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"  downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "minutesai-ami-downloader"})
    for attempt in range(5):  # the Edinburgh mirror intermittently returns 503
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            break
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 4:
                raise
            print(f"    retry {attempt + 1} after {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    tmp.rename(dest)
    return dest


def meeting_list(subset: str = "test") -> List[str]:
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}")
    path = _fetch(f"{SETUP_URL}/lists/{subset}.meetings.txt", AMI_DIR / "lists" / f"{subset}.meetings.txt", quiet=True)
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def download_annotations() -> Path:
    out = AMI_DIR / "annotations"
    if (out / "words").is_dir():
        return out
    zpath = _fetch(ANNOT_URL, AMI_DIR / "ami_public_manual_1.6.2.zip")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out)
    return out


def download_meeting(meeting: str, subset: str) -> Dict[str, Path]:
    audio = _fetch(AUDIO_URL.format(m=meeting), AMI_DIR / "audio" / f"{meeting}.Mix-Headset.wav")
    rttm = _fetch(
        f"{SETUP_URL}/only_words/rttms/{subset}/{meeting}.rttm",
        AMI_DIR / "rttm" / f"{meeting}.rttm",
        quiet=True,
    )
    return {"audio": audio, "rttm": rttm}


def audio_path(meeting: str) -> Path:
    return AMI_DIR / "audio" / f"{meeting}.Mix-Headset.wav"


def load_rttm(meeting: str) -> List[RefSegment]:
    segs = []
    for ln in (AMI_DIR / "rttm" / f"{meeting}.rttm").read_text().splitlines():
        p = ln.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            start, dur = float(p[3]), float(p[4])
            segs.append(RefSegment(start, start + dur, p[7]))
    return sorted(segs, key=lambda s: s.start)


def load_reference_words(meeting: str) -> List[tuple]:
    """Return (start, end, speaker_letter, word) for every spoken word, time-sorted."""
    words_dir = AMI_DIR / "annotations" / "words"
    out = []
    for f in sorted(words_dir.glob(f"{meeting}.*.words.xml")):
        spk = f.name.split(".")[1]
        for el in ET.parse(f).getroot():
            if el.tag != "w" or el.get("punc") == "true" or not (el.text or "").strip():
                continue
            try:
                st, en = float(el.get("starttime")), float(el.get("endtime"))
            except (TypeError, ValueError):
                continue
            out.append((st, en, spk, el.text.strip()))
    return sorted(out)


def load_reference_text(meeting: str) -> str:
    return " ".join(w[3] for w in load_reference_words(meeting))


def load_summary(meeting: str) -> Optional[AmiSummary]:
    """Hand-written AMI abstractive summary (only exists for scenario meetings ES/IS/TS)."""
    path = AMI_DIR / "annotations" / "abstractive" / f"{meeting}.abssumm.xml"
    if not path.exists():
        return None
    summ = AmiSummary()
    for section in ET.parse(path).getroot().iter():
        tag = section.tag.split("}")[-1]
        if tag in ("abstract", "decisions", "actions", "problems"):
            sents = [re.sub(r"\s+", " ", s.text or "").strip() for s in section if (s.text or "").strip()]
            setattr(summ, tag, sents)
    return summ
