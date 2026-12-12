"""Structured minutes + action items from a speaker-attributed transcript.

Output schema (stored as JSON on the meeting):
{
  "title": str, "summary": str,
  "attendees": [str],
  "agenda": [{"topic": str, "discussion": str, "speakers": [str]}],
  "decisions": [{"decision": str, "made_by": str|null}],
  "action_items": [{"task", "owner", "due_text", "due_date" (YYYY-MM-DD|null),
                    "priority", "evidence", "source_time"}],
  "open_questions": [str],
  "next_meeting": str|null
}

Design choices
* The LLM only *extracts*; due dates are resolved deterministically in Python
  (``dateparser`` relative to the meeting date), because LLMs are unreliable at calendar
  arithmetic ("next Friday" from 2026-12-06).
* Every action item must carry a short verbatim ``evidence`` quote + timestamp so a human can
  verify it against the transcript - the main guard against hallucinated tasks.
* Owners are snapped to known names (speakers/attendees) when they clearly match.
* Long meetings are processed map-reduce: per-chunk extraction, then a merge pass.
* If no LLM is available, a rule-based extractor still produces usable action items.
"""

from __future__ import annotations

import difflib
import json
import re
from datetime import date, datetime, timedelta
from typing import Callable, Dict, List, Optional, Sequence

from minutesai.align import Turn, fmt_ts
from minutesai.llm import LLMError, chat_json, resolve_provider

SYSTEM = """You are a meticulous minutes secretary for a university department office.
You receive a meeting transcript where each line is "[MM:SS] Speaker: text". Speaker names may
be real names or placeholders like "Guest 1". The transcript comes from speech recognition and
may contain recognition errors.

Write minutes in English (translate if the transcript is in another language).
Rules:
- Use ONLY information present in the transcript. Never invent names, dates or tasks.
- An action item is a concrete task someone agreed or was asked to do after the meeting.
  Do not include things already done, vague wishes, or general discussion.
- owner: the person responsible. If a speaker says "I'll do it", the owner is that speaker.
  If someone says "Ravi, can you ...", the owner is Ravi. Use null if nobody was assigned.
- due_text: the deadline exactly as said ("by Friday", "next week", "before the exam"), else null.
- evidence: a short verbatim quote (<= 25 words) from the transcript supporting the item,
  and time: the [MM:SS] timestamp of that line.
- priority: "high" if urgent/blocking/deadline-critical, "low" if optional, else "medium".
- decisions: only conclusions the group explicitly agreed on or the chair explicitly ruled.
  Proposals, preferences and ideas that were merely discussed are NOT decisions, and task
  assignments ("X will do Y by Z") belong in action_items, not decisions. Empty list is fine.
- next_meeting: only if a date/time was explicitly stated; copy it as said. Do not compute times.
- speaker_names: when a placeholder speaker (e.g. "Guest 2") states their own name ("I'm Sarah",
  "this is Ravi from admissions") or is clearly addressed by name right before answering,
  report {"speaker": "Guest 2", "name": "Sarah", "evidence": "<quote>"}. Only when certain.
Return ONLY JSON matching the requested schema."""

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "agenda": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "discussion": {"type": "string"},
                    "speakers": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic", "discussion", "speakers"],
            },
        },
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"decision": {"type": "string"}, "made_by": {"type": ["string", "null"]}},
                "required": ["decision", "made_by"],
            },
        },
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "owner": {"type": ["string", "null"]},
                    "due_text": {"type": ["string", "null"]},
                    "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                    "evidence": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["task", "owner", "due_text", "priority", "evidence", "time"],
            },
        },
        "open_questions": {"type": "array", "items": {"type": "string"}},
        "next_meeting": {"type": ["string", "null"]},
        "speaker_names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"speaker": {"type": "string"}, "name": {"type": "string"}, "evidence": {"type": "string"}},
                "required": ["speaker", "name", "evidence"],
            },
        },
    },
    "required": ["title", "summary", "agenda", "decisions", "action_items", "open_questions", "next_meeting", "speaker_names"],
}

USER_TEMPLATE = """Meeting title (may be empty): {title}
Meeting date: {date} ({weekday})
Known attendees: {attendees}

Produce JSON with keys: title (if none given, a short descriptive title from the content),
summary (4-6 sentences), agenda (one entry per distinct topic, in order, with 2-4 sentence
discussion and the speakers involved), decisions, action_items, open_questions, next_meeting,
speaker_names.

TRANSCRIPT
{transcript}"""

MERGE_TEMPLATE = """The meeting below was too long for one pass, so it was processed in {n} consecutive
parts. Merge the partial minutes into ONE final JSON with the same schema: write a single
summary of the whole meeting, combine agenda topics that continue across parts, and keep every
distinct action item and decision (remove only true duplicates, keeping the most specific
version and its evidence/time).

Meeting title: {title}
Meeting date: {date}
Known attendees: {attendees}

PARTIAL MINUTES
{parts}"""


# ----------------------------------------------------------------------------- helpers
def render_transcript(turns: Sequence[Turn], names: Dict[str, str]) -> str:
    return "\n".join(f"[{fmt_ts(t.start)}] {names.get(t.speaker, t.speaker)}: {t.text}" for t in turns)


def _chunks(lines: List[str], max_words: int) -> List[str]:
    out, buf, n = [], [], 0
    for ln in lines:
        w = len(ln.split())
        if buf and n + w > max_words:
            out.append("\n".join(buf))
            buf, n = [], 0
        buf.append(ln)
        n += w
    if buf:
        out.append("\n".join(buf))
    return out


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def resolve_due_date(text: Optional[str], meeting_date: date) -> Optional[str]:
    """Turn a spoken deadline into an ISO date relative to the meeting date."""
    if not text:
        return None
    t = text.lower().strip()
    t = re.sub(r"^(by|before|on|until|till|due|no later than)\s+", "", t)
    t = re.sub(r"\b(the )?end of (the )?day\b", "today", t)
    base = meeting_date
    if re.search(r"\b(today|tonight)\b", t):
        return base.isoformat()
    if "tomorrow" in t:
        return (base + timedelta(days=1)).isoformat()
    if re.search(r"\bend of (the |this )?week\b", t) or t in ("this week", "within the week"):
        return (base + timedelta(days=(4 - base.weekday()) % 7)).isoformat()  # Friday
    if re.search(r"\bnext week\b", t) and not any(d in t for d in _WEEKDAYS):
        return (base + timedelta(days=7 - base.weekday() + 4)).isoformat()  # Friday next week
    if re.search(r"\bend of (the |this )?month\b", t):
        nxt = (base.replace(day=28) + timedelta(days=4)).replace(day=1)
        return (nxt - timedelta(days=1)).isoformat()
    m = re.search(r"\b(next|this|coming)?\s*(" + "|".join(_WEEKDAYS) + r")\b", t)
    if m:
        target = _WEEKDAYS.index(m.group(2))
        delta = (target - base.weekday()) % 7 or 7
        if m.group(1) == "next" and delta < 7 and (base + timedelta(days=delta)).isocalendar()[1] == base.isocalendar()[1]:
            delta += 7
        return (base + timedelta(days=delta)).isoformat()
    m = re.search(r"\b(?:in|within)\s+(\d+|a|one|two|three|four)\s+(day|week|month)s?\b", t)
    if m:
        n = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4}.get(m.group(1), None) or int(m.group(1))
        days = n * {"day": 1, "week": 7, "month": 30}[m.group(2)]
        return (base + timedelta(days=days)).isoformat()
    try:
        import dateparser

        dt = dateparser.parse(
            t,
            settings={
                "RELATIVE_BASE": datetime.combine(base, datetime.min.time()),
                "PREFER_DATES_FROM": "future",
                "PREFER_DAY_OF_MONTH": "first",
                "DATE_ORDER": "DMY",
            },
        )
    except Exception:
        dt = None
    if dt and base - timedelta(days=1) <= dt.date() <= base + timedelta(days=400):
        return dt.date().isoformat()
    return None


def _snap_name(name: Optional[str], known: Sequence[str]) -> Optional[str]:
    if not name or str(name).strip().lower() in {"null", "none", "unknown", "n/a", ""}:
        return None
    name = str(name).strip()
    for k in known:
        if k.lower() == name.lower():
            return k
    first = {k.split()[0].lower(): k for k in known if k and not k.startswith("Guest")}
    if name.split()[0].lower() in first:
        return first[name.split()[0].lower()]
    close = difflib.get_close_matches(name, list(known), n=1, cutoff=0.8)
    return close[0] if close else name


def _snap_names(value, known: Sequence[str]) -> Optional[str]:
    """'made_by' may be one name, a comma-separated string or a list -> 'A, B'."""
    if isinstance(value, (list, tuple)):
        parts = value
    else:
        parts = re.split(r",|\band\b|&", str(value or ""))
    names = [n for n in (_snap_name(x, known) for x in parts) if n]
    return ", ".join(dict.fromkeys(names)) or None


def _parse_ts(ts) -> Optional[float]:
    if ts is None:
        return None
    parts = [p for p in re.findall(r"\d+", str(ts))]
    if not parts:
        return None
    vals = [int(p) for p in parts[-3:]]
    sec = 0
    for v in vals:
        sec = sec * 60 + v
    return float(sec)


def _clean(raw: dict, meeting_date: date, known: Sequence[str]) -> dict:
    out = {
        "title": str(raw.get("title") or "").strip(),
        "summary": str(raw.get("summary") or "").strip(),
        "agenda": [],
        "decisions": [],
        "action_items": [],
        "open_questions": [str(q) for q in raw.get("open_questions") or [] if str(q).strip()],
        "next_meeting": raw.get("next_meeting") or None,
        "speaker_names": [],
    }
    placeholders = {k for k in known if k.startswith("Guest") or k == "Unknown"}
    for sn in raw.get("speaker_names") or []:
        if isinstance(sn, dict) and sn.get("speaker") in placeholders and str(sn.get("name") or "").strip():
            if not any(x["speaker"] == sn["speaker"] for x in out["speaker_names"]):
                out["speaker_names"].append({"speaker": sn["speaker"], "name": str(sn["name"]).strip(),
                                             "evidence": str(sn.get("evidence") or "").strip()})
    for t in raw.get("agenda") or []:
        if isinstance(t, dict) and t.get("topic"):
            out["agenda"].append({
                "topic": str(t["topic"]).strip(),
                "discussion": str(t.get("discussion") or "").strip(),
                "speakers": [s for s in (_snap_name(x, known) for x in t.get("speakers") or []) if s],
            })
    for d in raw.get("decisions") or []:
        if isinstance(d, str):
            d = {"decision": d, "made_by": None}
        if isinstance(d, dict) and d.get("decision"):
            out["decisions"].append({"decision": str(d["decision"]).strip(), "made_by": _snap_names(d.get("made_by"), known)})
    seen = set()
    for a in raw.get("action_items") or []:
        if isinstance(a, str):
            a = {"task": a}
        if not isinstance(a, dict) or not str(a.get("task") or "").strip():
            continue
        task = str(a["task"]).strip()
        key = re.sub(r"\W+", " ", task.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        due_text = a.get("due_text") or a.get("due") or None
        if isinstance(due_text, str) and due_text.strip().lower() in {"null", "none", ""}:
            due_text = None
        out["action_items"].append({
            "task": task,
            "owner": _snap_name(a.get("owner"), known),
            "due_text": due_text,
            "due_date": resolve_due_date(due_text, meeting_date),
            "priority": a.get("priority") if a.get("priority") in ("high", "medium", "low") else "medium",
            "evidence": str(a.get("evidence") or "").strip(),
            "source_time": _parse_ts(a.get("time") or a.get("source_time")),
        })
    return out


# --------------------------------------------------------------------- generation
def generate_minutes(
    turns: Sequence[Turn],
    names: Dict[str, str],
    meeting_date: date,
    title: str = "",
    attendees: Sequence[str] = (),
    provider: Optional[str] = None,
    max_words_per_pass: int = 7000,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Return cleaned minutes dict + ``_meta`` (provider, passes, warnings)."""
    attendees = [a.strip() for a in attendees if a.strip()]
    known = sorted({*names.values(), *attendees})
    transcript = render_transcript(turns, names)
    meta = {"provider": None, "passes": 0, "warning": None}
    p = resolve_provider(provider)
    ctx = dict(title=title or "(none)", date=meeting_date.isoformat(), weekday=meeting_date.strftime("%A"),
               attendees=", ".join(attendees) or "(not provided)")

    if p != "offline" and transcript.strip():
        try:
            chunks = _chunks(transcript.splitlines(), max_words_per_pass)
            if len(chunks) == 1:
                if progress:
                    progress(f"Writing minutes with {p}")
                raw, label = chat_json(SYSTEM, USER_TEMPLATE.format(transcript=chunks[0], **ctx), provider=p, schema=SCHEMA)
                meta.update(provider=label, passes=1)
            else:
                parts = []
                for i, ch in enumerate(chunks, 1):
                    if progress:
                        progress(f"Writing minutes with {p}: part {i}/{len(chunks)}")
                    part, label = chat_json(SYSTEM, USER_TEMPLATE.format(transcript=ch, **ctx), provider=p, schema=SCHEMA)
                    parts.append(json.dumps(part, ensure_ascii=False))
                if progress:
                    progress("Merging partial minutes")
                raw, label = chat_json(
                    SYSTEM,
                    MERGE_TEMPLATE.format(n=len(chunks), parts="\n\n".join(f"PART {i}:\n{x}" for i, x in enumerate(parts, 1)), **ctx),
                    provider=p, schema=SCHEMA, max_tokens=4000,
                )
                meta.update(provider=label, passes=len(chunks) + 1)
            minutes = _clean(raw, meeting_date, known)
            minutes["title"] = title or minutes["title"] or "Meeting"
            minutes["attendees"] = attendees
            minutes["_meta"] = meta
            return minutes
        except LLMError as exc:
            meta["warning"] = f"LLM unavailable ({exc}); used rule-based extraction."
    elif p == "offline":
        meta["warning"] = "No LLM configured; used rule-based extraction (start Ollama or add an API key for full minutes)."

    minutes = rule_based_minutes(turns, names, meeting_date, title)
    minutes["attendees"] = attendees
    meta["provider"] = "rule-based"
    minutes["_meta"] = meta
    return minutes


# ------------------------------------------------------------------ offline fallback
_ACTION_PATTERNS = [
    r"\b(i'll|i will|i'm going to|i am going to|i can)\b.{3,}",
    r"\b(can you|could you|would you|will you|please)\b.{3,}",
    r"\b(we need to|we have to|we should|we must|let's|let us)\b.{3,}",
    r"\b(\w+) (will|should|needs to|has to) (send|prepare|draft|share|book|update|check|submit|email|contact|finish|complete|review|circulate|arrange)\b.{2,}",
]
_DUE_RE = re.compile(
    r"\b(by|before|until|on|within|in)\s+(the\s+)?(end of (the )?(day|week|month)|next week|tomorrow|today|"
    r"(next |this )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)|\d+\s+(days?|weeks?)|"
    r"\d{1,2}(st|nd|rd|th)?( of)? \w+)",
    re.I,
)


def rule_based_minutes(turns: Sequence[Turn], names: Dict[str, str], meeting_date: date, title: str = "") -> dict:
    items, seen = [], set()
    for t in turns:
        spk = names.get(t.speaker, t.speaker)
        for sent in re.split(r"(?<=[.!?])\s+", t.text):
            low = sent.lower()
            if len(sent.split()) < 5 or sent.endswith("?") and not re.search(r"\b(can|could|would|will) you\b", low):
                continue
            if not any(re.search(p, low) for p in _ACTION_PATTERNS):
                continue
            due = _DUE_RE.search(sent)
            key = low[:60]
            if key in seen:
                continue
            seen.add(key)
            owner = spk if re.search(r"\b(i'll|i will|i'm going to|i am going to|i can)\b", low) else None
            items.append({
                "task": sent.strip(),
                "owner": owner,
                "due_text": due.group(0) if due else None,
                "due_date": resolve_due_date(due.group(0), meeting_date) if due else None,
                "priority": "medium",
                "evidence": sent.strip()[:200],
                "source_time": t.start,
            })
    talk: Dict[str, int] = {}
    for t in turns:
        n = names.get(t.speaker, t.speaker)
        talk[n] = talk.get(n, 0) + len(t.text.split())
    summary = (
        f"Meeting with {len(talk)} speaker(s); {sum(talk.values())} words transcribed. "
        f"Most active: {', '.join(k for k, _ in sorted(talk.items(), key=lambda kv: -kv[1])[:3])}. "
        "(Automatic summary unavailable without an LLM - candidate action items were extracted by rules "
        "and should be reviewed.)"
    )
    return {
        "title": title or "Meeting",
        "summary": summary,
        "agenda": [],
        "decisions": [],
        "action_items": items[:25],
        "open_questions": [],
        "next_meeting": None,
        "speaker_names": [],
    }
