"""Evaluate MinutesAI on the AMI Meeting Corpus test set.

    python scripts/download_ami.py --subset test --all     # once
    python scripts/evaluate_ami.py                         # everything (~30-40 min on an M-series Mac)
    python scripts/evaluate_ami.py --skip-asr --skip-minutes

Reports (written to outputs/ami_eval.json and outputs/ami_eval.md):
 1. Diarization DER on all 16 test meetings - ECAPA (ours) vs the MFCC classical baseline.
 2. Speaker recognition across meetings: voices enrolled from meeting "a" of each series
    (ES2004, IS1009, TS3003, EN2002 - same 4 people in a/b/c/d) and recognised in b/c/d
    among all 16 enrolled people; plus open-set rejection (one person left un-enrolled must
    come out as "Guest", not be mistaken for someone else).
 3. ASR word error rate (Whisper) against AMI's manual transcripts.
 4. Minutes quality: ROUGE of our summary / decisions / action items vs AMI's human-written
    abstractive summaries (scenario meetings only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.optimize import linear_sum_assignment  # noqa: E402

from minutesai import ami  # noqa: E402
from minutesai.align import build_turns  # noqa: E402
from minutesai.asr import Transcript, Word, transcribe  # noqa: E402
from minutesai.audio import load_audio, speech_regions  # noqa: E402
from minutesai.config import OUTPUTS_DIR, WHISPER_MODEL  # noqa: E402
from minutesai.diarization import diarize  # noqa: E402
from minutesai.metrics import compute_der, compute_wer, rouge  # noqa: E402
from minutesai.minutes import generate_minutes  # noqa: E402
from minutesai.speakers import identify  # noqa: E402

CACHE = OUTPUTS_DIR / "ami_cache"
ASR_MEETINGS = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]


def hyp_to_ref(ref, hyp) -> dict:
    """Map each hypothesis speaker to the reference speaker it overlaps most (one-to-one)."""
    r_spk = sorted({s.speaker for s in ref})
    h_spk = sorted({s.speaker for s in hyp})
    co = np.zeros((len(h_spk), len(r_spk)))
    for h in hyp:
        for r in ref:
            ov = min(h.end, r.end) - max(h.start, r.start)
            if ov > 0:
                co[h_spk.index(h.speaker), r_spk.index(r.speaker)] += ov
    rows, cols = linear_sum_assignment(-co)
    return {h_spk[i]: r_spk[j] for i, j in zip(rows, cols) if co[i, j] > 0}


def eval_diarization(meetings, backends):
    rows, cache = [], {}
    for m in meetings:
        audio = load_audio(ami.audio_path(m))
        regions = speech_regions(audio)
        ref = ami.load_rttm(m)
        for b in backends:
            t = time.time()
            d = diarize(audio, backend=b, regions=regions)
            full = compute_der(ref, d.segments, collar=0.25)
            no_ov = compute_der(ref, d.segments, collar=0.25, skip_overlap=True)
            rows.append({"meeting": m, "backend": b, "der": full.der, "missed": full.missed, "false_alarm": full.false_alarm,
                         "confusion": full.confusion, "der_no_overlap": no_ov.der, "ref_speakers": full.n_ref_speakers,
                         "hyp_speakers": full.n_hyp_speakers, "sec": round(time.time() - t, 1)})
            print(f"  {m} {b:5s} DER={full.der:.3f} (no-ovl {no_ov.der:.3f}) spk {full.n_hyp_speakers}/{full.n_ref_speakers}", flush=True)
            if b == "ecapa":
                cache[m] = d
    summary = {}
    for b in backends:
        r = [x for x in rows if x["backend"] == b]
        tot = sum(1 for x in r)
        summary[b] = {k: round(float(np.mean([x[k] for x in r])), 4) for k in ("der", "missed", "false_alarm", "confusion", "der_no_overlap")}
        summary[b]["speaker_count_exact"] = f"{sum(x['hyp_speakers'] == x['ref_speakers'] for x in r)}/{tot}"
    return {"per_meeting": rows, "mean": summary}, cache


def eval_speaker_id(dias: dict, threshold: float):
    series = defaultdict(list)
    for m in dias:
        series[m[:-1]].append(m)
    enrolled = []  # (person_id, name, voiceprint) where name = AMI global speaker id
    mappings = {m: hyp_to_ref(ami.load_rttm(m), d.segments) for m, d in dias.items()}
    for s, ms in series.items():
        first = sorted(ms)[0]
        for h, r in mappings[first].items():
            if h in dias[first].centroids:
                enrolled.append((len(enrolled), r, dias[first].centroids[h]))

    closed = {"correct": 0.0, "total": 0.0}
    target, nontarget = [], []
    open_set = {"rejected": 0, "false_accept": 0, "total": 0}
    for s, ms in series.items():
        for m in sorted(ms)[1:]:
            d, mp = dias[m], mappings[m]
            talk = d.speaking_time()
            res = identify(d.centroids, enrolled, threshold=threshold)
            for h, match in res.items():
                truth = mp.get(h)
                if truth is None:
                    continue
                closed["total"] += talk.get(h, 0)
                closed["correct"] += talk.get(h, 0) * (match.name == truth)
                for pid, name, v in enrolled:
                    sc = float(np.dot(d.centroids[h], v))
                    (target if name == truth else nontarget).append(sc)
            # Open-set: remove each true speaker's enrollment in turn; they must become a Guest.
            for h, truth in mp.items():
                reduced = [e for e in enrolled if e[1] != truth]
                r2 = identify({h: d.centroids[h]}, reduced, threshold=threshold)[h]
                open_set["total"] += 1
                open_set["rejected" if r2.person_id is None else "false_accept"] += 1
    t, n = np.array(target), np.array(nontarget)
    thr_grid = np.linspace(-0.2, 1.0, 241)
    far = np.array([(n >= x).mean() for x in thr_grid])
    frr = np.array([(t < x).mean() for x in thr_grid])
    i = int(np.argmin(np.abs(far - frr)))
    return {
        "enrolled_people": len(enrolled),
        "threshold": threshold,
        "closed_set_accuracy_by_time": round(closed["correct"] / max(closed["total"], 1e-9), 4),
        "open_set_correct_rejection": round(open_set["rejected"] / max(open_set["total"], 1), 4),
        "open_set_trials": open_set["total"],
        "target_score_mean": round(float(t.mean()), 3),
        "nontarget_score_mean": round(float(n.mean()), 3),
        "eer": round(float((far[i] + frr[i]) / 2), 4),
        "eer_threshold": round(float(thr_grid[i]), 3),
    }


def cached_transcript(m: str, audio, model: str) -> Transcript:
    path = CACHE / f"{m}.{model}.json"
    if path.exists():
        d = json.loads(path.read_text())
        return Transcript([Word(**w) for w in d["words"]], d["language"], d["duration"])
    t = time.time()
    tr = transcribe(audio, model=model)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"words": [w.__dict__ for w in tr.words], "language": tr.language,
                                "duration": tr.duration, "sec": time.time() - t}))
    return tr


def eval_asr_and_minutes(meetings, dias, model, do_minutes, provider):
    asr_rows, min_rows = [], []
    for m in meetings:
        audio = load_audio(ami.audio_path(m))
        t = time.time()
        tr = cached_transcript(m, audio, model)
        w = compute_wer(ami.load_reference_text(m), tr.text)
        asr_rows.append({"meeting": m, **w, "rtf": round(json.loads((CACHE / f"{m}.{model}.json").read_text()).get("sec", 0) / tr.duration, 3)})
        print(f"  {m} WER={w['wer']:.3f}", flush=True)
        summ = ami.load_summary(m)
        if not do_minutes or summ is None:
            continue
        d = dias.get(m) or diarize(audio)
        turns = build_turns(tr.words, d.segments)
        names = {s: f"Speaker {i + 1}" for i, s in enumerate(d.speakers)}
        t = time.time()
        mn = generate_minutes(turns, names, date(2026, 1, 1), provider=provider)
        ours_actions = " ".join(a["task"] for a in mn["action_items"])
        ours_dec = " ".join(x["decision"] for x in mn["decisions"])
        row = {
            "meeting": m, "provider": mn["_meta"]["provider"], "sec": round(time.time() - t, 1),
            "summary_vs_abstract": rouge(" ".join(summ.abstract), mn["summary"]),
            "actions_vs_ami_actions": rouge(" ".join(summ.actions), ours_actions),
            "decisions_vs_ami_decisions": rouge(" ".join(summ.decisions), ours_dec),
            "n_actions": {"ours": len(mn["action_items"]), "ami": len(summ.actions)},
            "n_decisions": {"ours": len(mn["decisions"]), "ami": len([x for x in summ.decisions if x.upper() != "NA."])},
            "ours": {"summary": mn["summary"], "actions": [a["task"] for a in mn["action_items"]], "decisions": [x["decision"] for x in mn["decisions"]]},
            "ami": {"abstract": summ.abstract, "actions": summ.actions, "decisions": summ.decisions},
        }
        min_rows.append(row)
        print(f"  {m} minutes ROUGE-1 summary={row['summary_vs_abstract']['rouge1']:.3f} actions={row['actions_vs_ami_actions']['rouge1']:.3f}", flush=True)
    out = {"asr": {"model": model, "per_meeting": asr_rows, "mean_wer": round(float(np.mean([r["wer"] for r in asr_rows])), 4)}}
    if min_rows:
        out["minutes"] = {
            "per_meeting": min_rows,
            "mean_rouge1": {k: round(float(np.mean([r[k]["rouge1"] for r in min_rows])), 4)
                            for k in ("summary_vs_abstract", "actions_vs_ami_actions", "decisions_vs_ami_decisions")},
            "mean_rougeL": {k: round(float(np.mean([r[k]["rougeL"] for r in min_rows])), 4)
                            for k in ("summary_vs_abstract", "actions_vs_ami_actions", "decisions_vs_ami_decisions")},
        }
    return out


def to_markdown(res: dict) -> str:
    L = ["# MinutesAI - AMI test-set evaluation", ""]
    if "diarization" in res:
        L += ["## Diarization (16 meetings, collar 0.25 s, overlap scored)", "",
              "| Embedding | DER | Missed | False alarm | Confusion | DER excl. overlap | Speaker count exact |", "|---|---|---|---|---|---|---|"]
        for b, s in res["diarization"]["mean"].items():
            L.append(f"| {b} | {s['der']:.1%} | {s['missed']:.1%} | {s['false_alarm']:.1%} | {s['confusion']:.1%} | {s['der_no_overlap']:.1%} | {s['speaker_count_exact']} |")
        L.append("")
    if "speaker_id" in res:
        s = res["speaker_id"]
        L += ["## Speaker recognition across meetings", "",
              f"- Enrolled from meeting *a* of each series: **{s['enrolled_people']} people**; tested on meetings b/c/d.",
              f"- Closed-set accuracy (weighted by speaking time): **{s['closed_set_accuracy_by_time']:.1%}**",
              f"- Open-set: un-enrolled person correctly left as Guest: **{s['open_set_correct_rejection']:.1%}** of {s['open_set_trials']} trials",
              f"- Score separation: same person {s['target_score_mean']:.2f} vs different {s['nontarget_score_mean']:.2f}; EER {s['eer']:.1%} at threshold {s['eer_threshold']} (used: {s['threshold']})", ""]
    if "asr" in res:
        a = res["asr"]
        L += [f"## Speech recognition (Whisper `{a['model']}`)", "", "| Meeting | WER | Real-time factor |", "|---|---|---|"]
        L += [f"| {r['meeting']} | {r['wer']:.1%} | {r['rtf']} |" for r in a["per_meeting"]]
        L += [f"| **mean** | **{a['mean_wer']:.1%}** | |", ""]
    if "minutes" in res:
        mm = res["minutes"]
        L += ["## Minutes vs AMI human summaries (ROUGE-1 / ROUGE-L F1)", "", "| Section | ROUGE-1 | ROUGE-L |", "|---|---|---|"]
        for k in mm["mean_rouge1"]:
            L.append(f"| {k} | {mm['mean_rouge1'][k]:.3f} | {mm['mean_rougeL'][k]:.3f} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meetings", nargs="*", default=None)
    ap.add_argument("--skip-mfcc", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--skip-minutes", action="store_true")
    ap.add_argument("--whisper", default=WHISPER_MODEL)
    ap.add_argument("--llm", default=None)
    ap.add_argument("--id-threshold", type=float, default=None)
    args = ap.parse_args()

    from minutesai.config import SPEAKER_MATCH_THRESHOLD

    meetings = args.meetings or [m for m in ami.meeting_list("test") if ami.audio_path(m).exists()]
    res: dict = {"meetings": meetings}
    print(f"1. Diarization on {len(meetings)} meetings", flush=True)
    res["diarization"], dias = eval_diarization(meetings, ["ecapa"] + ([] if args.skip_mfcc else ["mfcc"]))
    print("2. Speaker recognition across meetings", flush=True)
    res["speaker_id"] = eval_speaker_id(dias, args.id_threshold or SPEAKER_MATCH_THRESHOLD)
    if not args.skip_asr:
        print("3. ASR (+ minutes)", flush=True)
        res.update(eval_asr_and_minutes([m for m in ASR_MEETINGS if m in meetings], dias, args.whisper, not args.skip_minutes, args.llm))
    OUTPUTS_DIR.mkdir(exist_ok=True)
    (OUTPUTS_DIR / "ami_eval.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (OUTPUTS_DIR / "ami_eval.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
