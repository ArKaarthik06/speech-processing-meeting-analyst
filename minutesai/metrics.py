"""Evaluation metrics: DER (diarization), WER (ASR), ROUGE (minutes vs human summaries)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class DERResult:
    der: float
    missed: float
    false_alarm: float
    confusion: float
    total_ref_sec: float
    n_ref_speakers: int
    n_hyp_speakers: int

    def as_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in self.__dict__.items()}


def _activity(segs: Iterable, speakers: List[str], n: int, step: float) -> np.ndarray:
    idx = {s: i for i, s in enumerate(speakers)}
    act = np.zeros((n, len(speakers)), dtype=bool)
    for s in segs:
        a, b = int(round(s.start / step)), min(n, int(round(s.end / step)))
        if b > a:
            act[a:b, idx[s.speaker]] = True
    return act


def compute_der(reference: Sequence, hypothesis: Sequence, collar: float = 0.25, skip_overlap: bool = False, step: float = 0.01) -> DERResult:
    """NIST-style DER with optimal one-to-one speaker mapping (Hungarian algorithm).

    Segments need ``.start``, ``.end``, ``.speaker``. Reference may contain overlapping
    speech. ``collar`` seconds around every reference boundary are not scored (0.25 s is the
    usual AMI convention). Labels never need to match by name - SPEAKER_00 vs FEE013 is fine.
    """
    ref_spk = sorted({s.speaker for s in reference})
    hyp_spk = sorted({s.speaker for s in hypothesis})
    end = max([s.end for s in reference] + [s.end for s in hypothesis] + [0.0])
    n = int(np.ceil(end / step)) + 1
    R = _activity(reference, ref_spk, n, step)
    H = _activity(hypothesis, hyp_spk, n, step)

    scored = np.ones(n, dtype=bool)
    if collar > 0:
        c = int(round(collar / step))
        for s in reference:
            for t in (s.start, s.end):
                i = int(round(t / step))
                scored[max(0, i - c) : i + c] = False
    if skip_overlap:
        scored &= R.sum(1) <= 1
    R, H = R[scored], H[scored]

    # Optimal mapping maximises total co-occurring time.
    co = R.T.astype(np.int32) @ H.astype(np.int32) if len(ref_spk) and len(hyp_spk) else np.zeros((len(ref_spk), len(hyp_spk)))
    mapped = np.zeros_like(R)
    if co.size:
        ri, hi = linear_sum_assignment(-co)
        for r, h in zip(ri, hi):
            mapped[:, r] = H[:, h]
    n_ref, n_hyp = R.sum(1), H.sum(1)
    correct = (R & mapped).sum(1)
    total = n_ref.sum()
    if total == 0:
        return DERResult(0, 0, 0, 0, 0, len(ref_spk), len(hyp_spk))
    missed = np.maximum(0, n_ref - n_hyp).sum()
    fa = np.maximum(0, n_hyp - n_ref).sum()
    conf = (np.minimum(n_ref, n_hyp) - correct).sum()
    return DERResult(
        der=float((missed + fa + conf) / total),
        missed=float(missed / total),
        false_alarm=float(fa / total),
        confusion=float(conf / total),
        total_ref_sec=float(total * step),
        n_ref_speakers=len(ref_spk),
        n_hyp_speakers=len(hyp_spk),
    )


_FILLERS = {"um", "uh", "hmm", "mm", "mm-hmm", "uh-huh", "mmhmm", "uhhuh", "ah", "oh", "er", "erm", "eh"}


def normalize_text(text: str) -> str:
    text = text.lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    words = [w.strip("'") for w in text.split()]
    return " ".join(w for w in words if w and w not in _FILLERS)


def compute_wer(reference: str, hypothesis: str) -> dict:
    import jiwer

    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    out = jiwer.process_words(ref, hyp)
    return {
        "wer": round(out.wer, 4),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": len(ref.split()),
    }


def rouge(reference: str, hypothesis: str) -> dict:
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    s = sc.score(reference or "", hypothesis or "")
    return {k: round(v.fmeasure, 4) for k, v in s.items()}
