from datetime import date

import numpy as np
import pytest

from minutesai.align import build_turns
from minutesai.asr import Word
from minutesai.diarization import Segment
from minutesai.metrics import compute_der, compute_wer
from minutesai.minutes import _clean, resolve_due_date, rule_based_minutes
from minutesai.speakers import identify
from minutesai.store import Store

SAT = date(2026, 12, 5)  # a Saturday
MON = date(2026, 12, 7)


# ---------------------------------------------------------------- DER
def test_der_label_names_do_not_matter():
    ref = [Segment(0, 10, "alice"), Segment(10, 20, "bob")]
    hyp = [Segment(0, 10, "SPEAKER_01"), Segment(10, 20, "SPEAKER_00")]
    assert compute_der(ref, hyp, collar=0).der == pytest.approx(0, abs=1e-3)


def test_der_components():
    ref = [Segment(0, 10, "a"), Segment(10, 20, "b")]
    hyp = [Segment(0, 10, "x"), Segment(10, 15, "x")]  # 5 s confusion, 5 s missed
    r = compute_der(ref, hyp, collar=0)
    assert r.confusion == pytest.approx(0.25, abs=0.01)
    assert r.missed == pytest.approx(0.25, abs=0.01)
    assert r.false_alarm == pytest.approx(0, abs=0.01)


def test_der_overlap_in_reference():
    ref = [Segment(0, 10, "a"), Segment(5, 10, "b")]
    hyp = [Segment(0, 10, "x")]
    r = compute_der(ref, hyp, collar=0)
    assert r.missed == pytest.approx(5 / 15, abs=0.01)


def test_wer_normalisation():
    assert compute_wer("Um, the BUDGET is ready.", "the budget is ready")["wer"] == 0


# ---------------------------------------------------------- due dates
@pytest.mark.parametrize(
    "text,base,expected",
    [
        ("by Friday", SAT, "2026-12-11"),
        ("tomorrow", MON, "2026-12-08"),
        ("end of the week", MON, "2026-12-11"),
        ("next week", MON, "2026-12-18"),
        ("next Friday", MON, "2026-12-18"),
        ("in two weeks", MON, "2026-12-21"),
        ("by 15th December", MON, "2026-12-15"),
        ("end of the month", MON, "2026-12-31"),
        ("before the exam", MON, None),
        (None, MON, None),
    ],
)
def test_resolve_due_date(text, base, expected):
    assert resolve_due_date(text, base) == expected


def test_clean_snaps_owner_and_resolves_date():
    raw = {
        "title": "Exam planning",
        "summary": "s",
        "action_items": [
            {"task": "Send timetable", "owner": "priya", "due_text": "by Friday", "priority": "high", "evidence": "q", "time": "12:03"},
            {"task": "Send timetable", "owner": "Priya", "due_text": None, "priority": "x", "evidence": "", "time": ""},
        ],
        "decisions": ["Exams start Jan 5"],
    }
    out = _clean(raw, SAT, ["Priya Raman", "Guest 1"])
    assert len(out["action_items"]) == 1  # duplicate removed
    a = out["action_items"][0]
    assert a["owner"] == "Priya Raman" and a["due_date"] == "2026-12-11" and a["source_time"] == 723
    assert out["decisions"][0] == {"decision": "Exams start Jan 5", "made_by": None}
    raw["decisions"] = [{"decision": "d", "made_by": "Guest 1, priya"}, {"decision": "e", "made_by": ["Guest 1", "Priya"]}]
    out = _clean(raw, SAT, ["Priya Raman", "Guest 1"])
    assert [d["made_by"] for d in out["decisions"]] == ["Guest 1, Priya Raman", "Guest 1, Priya Raman"]


def test_rule_based_finds_commitments():
    turns = build_turns(
        [Word(0, 1, "I'll"), Word(1, 2, "send"), Word(2, 3, "the"), Word(3, 4, "circular"), Word(4, 5, "by"), Word(5, 6, "Friday.")],
        [Segment(0, 6, "SPEAKER_00")],
    )
    m = rule_based_minutes(turns, {"SPEAKER_00": "Ravi"}, SAT)
    assert m["action_items"][0]["owner"] == "Ravi"
    assert m["action_items"][0]["due_date"] == "2026-12-11"


# ------------------------------------------------- identification / alignment
def test_identify_one_to_one_and_guests():
    rng = np.random.default_rng(0)
    a, b, c = (v / np.linalg.norm(v) for v in rng.standard_normal((3, 192)))
    enrolled = [(1, "Asha", a), (2, "Bala", b)]
    cents = {"SPEAKER_00": b + 0.1 * a, "SPEAKER_01": a + 0.05 * b, "SPEAKER_02": c}
    res = identify(cents, enrolled, threshold=0.5)
    assert res["SPEAKER_00"].name == "Bala"
    assert res["SPEAKER_01"].name == "Asha"
    assert res["SPEAKER_02"].name == "Guest 1" and res["SPEAKER_02"].person_id is None


def test_build_turns_merges_and_splits():
    words = [Word(0, 0.5, "hello"), Word(0.6, 1.0, "all"), Word(2.1, 2.5, "hi"), Word(9, 9.5, "late")]
    segs = [Segment(0, 1.2, "A"), Segment(2, 3, "B"), Segment(8.5, 10, "B")]
    turns = build_turns(words, segs)
    assert [(t.speaker, t.text) for t in turns] == [("A", "hello all"), ("B", "hi"), ("B", "late")]


# ----------------------------------------------------------------- store
def test_store_tracking_history_search(tmp_path):
    st = Store(tmp_path / "t.db")
    turns = build_turns([Word(0, 1, "Budget"), Word(1, 2, "approved")], [Segment(0, 2, "SPEAKER_00")])
    minutes = {"summary": "Lab budget approved", "agenda": [], "decisions": [{"decision": "x", "made_by": "Guest 1, Ravi"}],
               "action_items": [{"task": "Email vendor", "owner": "Guest 1", "due_date": "2020-01-01"}]}
    mid = st.save_meeting("Dept meeting", SAT, "a.wav", 60, "en",
                          [{"label": "SPEAKER_00", "display_name": "Guest 1", "centroid": np.ones(192)}],
                          turns, minutes, {})
    a = st.actions(meeting_id=mid)[0]
    assert st.actions(overdue_only=True)[0]["id"] == a["id"]

    st.rename_speaker(mid, "SPEAKER_00", "Kavya", enroll_voice=True)
    assert st.actions(meeting_id=mid)[0]["owner"] == "Kavya"
    assert st.meeting(mid)["minutes"]["decisions"][0]["made_by"] == "Kavya, Ravi"
    assert len(st.voiceprints()) == 1

    st.update_action(a["id"], status="done")
    a2 = st.actions(meeting_id=mid)[0]
    assert a2["closed_at"] and a2["status"] == "done"
    fields = [h["field"] for h in st.action_history(a["id"])]
    assert fields == ["owner", "status"]
    with pytest.raises(ValueError):
        st.update_action(a["id"], status="finished")

    hits = st.search("budget")
    assert {h["kind"] for h in hits} == {"transcript", "minutes"}
    assert next(h for h in hits if h["kind"] == "transcript")["speaker"] == "Kavya"

    pid = st.people()[0]["id"]
    st.forget_voice(pid)
    assert st.voiceprints() == []


# ------------------------------------------------------------- clustering
@pytest.mark.parametrize("sizes", [[97, 39, 25, 20], [30, 30], [12, 12, 12]])
def test_spectral_counts_speakers_in_short_meetings(sizes):
    """Regression: a 2.5-min meeting (181 windows) was collapsed to 1 speaker because tiny
    neighbourhoods (p=2) shattered the affinity graph and produced a bogus eigengap."""
    from minutesai.diarization import _spectral
    from minutesai.embeddings import l2norm

    rng = np.random.default_rng(1)
    centres = l2norm(rng.standard_normal((len(sizes), 192)))
    x = l2norm(np.concatenate([c + 0.06 * rng.standard_normal((n, 192)) for c, n in zip(centres, sizes)]))
    labels = _spectral(x, None, 12)
    assert len(set(labels)) == len(sizes)
