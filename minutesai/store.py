"""SQLite persistence: meetings, transcripts, minutes, people/voiceprints, action items.

Single-file database (``data/minutesai.sqlite3``) - no server needed. Full-text search uses
SQLite FTS5. Every change to an action item is written to ``action_history`` so items are
auditable "to closure" (who changed what, when).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from minutesai.config import DB_PATH

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT, role TEXT,
    voice_consent INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS voiceprints (
    id INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    source TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    meeting_date TEXT NOT NULL,
    audio_name TEXT, audio_path TEXT, duration_sec REAL, language TEXT,
    minutes_json TEXT, settings_json TEXT,
    status TEXT NOT NULL DEFAULT 'draft',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meeting_speakers (
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    display_name TEXT NOT NULL,
    person_id INTEGER REFERENCES people(id) ON DELETE SET NULL,
    match_score REAL, speaking_sec REAL,
    centroid BLOB,
    PRIMARY KEY (meeting_id, label)
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    start REAL, end REAL, speaker_label TEXT, text TEXT
);
CREATE TABLE IF NOT EXISTS action_items (
    id INTEGER PRIMARY KEY,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    task TEXT NOT NULL,
    owner TEXT,
    due_date TEXT, due_text TEXT,
    priority TEXT DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'open',
    evidence TEXT, source_time REAL,
    notes TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, closed_at TEXT
);
CREATE TABLE IF NOT EXISTS action_history (
    id INTEGER PRIMARY KEY,
    action_id INTEGER NOT NULL REFERENCES action_items(id) ON DELETE CASCADE,
    at TEXT NOT NULL, field TEXT NOT NULL, old_value TEXT, new_value TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
    text, meeting_id UNINDEXED, kind UNINDEXED, ref_id UNINDEXED, start UNINDEXED,
    tokenize = 'porter unicode61'
);
"""

STATUSES = ("open", "in_progress", "done", "cancelled")
ACTION_FIELDS = ("task", "owner", "due_date", "due_text", "priority", "status", "notes")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def _vec(b: Optional[bytes]) -> Optional[np.ndarray]:
    return None if b is None else np.frombuffer(b, dtype=np.float32).copy()


class Store:
    def __init__(self, path: str | Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(meetings)")}
        if "audio_path" not in cols:
            self.db.execute("ALTER TABLE meetings ADD COLUMN audio_path TEXT")
            self.db.commit()

    # ------------------------------------------------------------------ people
    def add_person(self, name: str, email: str = "", role: str = "", voice_consent: bool = False) -> int:
        name = name.strip()
        if not name:
            raise ValueError("name is required")
        row = self.db.execute("SELECT id FROM people WHERE name = ?", (name,)).fetchone()
        if row:
            if voice_consent:
                self.db.execute("UPDATE people SET voice_consent = 1 WHERE id = ?", (row["id"],))
                self.db.commit()
            return row["id"]
        cur = self.db.execute(
            "INSERT INTO people (name, email, role, voice_consent, created_at) VALUES (?,?,?,?,?)",
            (name, email, role, int(voice_consent), _now()),
        )
        self.db.commit()
        return cur.lastrowid

    def people(self) -> List[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT p.*, COUNT(v.id) AS n_voiceprints FROM people p "
                "LEFT JOIN voiceprints v ON v.person_id = p.id GROUP BY p.id ORDER BY p.name"
            )
        ]

    def delete_person(self, person_id: int) -> None:
        self.db.execute("DELETE FROM people WHERE id = ?", (person_id,))
        self.db.commit()

    def forget_voice(self, person_id: int) -> None:
        """Right to erasure: drop biometric data but keep the person (and their tasks)."""
        self.db.execute("DELETE FROM voiceprints WHERE person_id = ?", (person_id,))
        self.db.execute("UPDATE people SET voice_consent = 0 WHERE id = ?", (person_id,))
        self.db.commit()

    def add_voiceprint(self, person_id: int, embedding: np.ndarray, source: str = "") -> None:
        self.db.execute(
            "INSERT INTO voiceprints (person_id, embedding, source, created_at) VALUES (?,?,?,?)",
            (person_id, _blob(embedding), source, _now()),
        )
        self.db.commit()

    def voiceprints(self) -> List[tuple]:
        rows = self.db.execute(
            "SELECT p.id, p.name, v.embedding FROM voiceprints v JOIN people p ON p.id = v.person_id "
            "WHERE p.voice_consent = 1"
        )
        return [(r["id"], r["name"], _vec(r["embedding"])) for r in rows]

    # ---------------------------------------------------------------- meetings
    def save_meeting(
        self,
        title: str,
        meeting_date: date,
        audio_name: str,
        duration_sec: float,
        language: str,
        speakers: Iterable[dict],
        turns: Iterable,
        minutes: dict,
        settings: dict,
    ) -> int:
        cur = self.db.execute(
            "INSERT INTO meetings (title, meeting_date, audio_name, duration_sec, language, minutes_json, "
            "settings_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (title, meeting_date.isoformat(), audio_name, duration_sec, language, json.dumps(minutes), json.dumps(settings), _now()),
        )
        mid = cur.lastrowid
        for s in speakers:
            self.db.execute(
                "INSERT INTO meeting_speakers (meeting_id, label, display_name, person_id, match_score, speaking_sec, centroid) "
                "VALUES (?,?,?,?,?,?,?)",
                (mid, s["label"], s["display_name"], s.get("person_id"), s.get("match_score"), s.get("speaking_sec"),
                 _blob(s["centroid"]) if s.get("centroid") is not None else None),
            )
        for t in turns:
            tid = self.db.execute(
                "INSERT INTO turns (meeting_id, start, end, speaker_label, text) VALUES (?,?,?,?,?)",
                (mid, t.start, t.end, t.speaker, t.text),
            ).lastrowid
            self.db.execute(
                "INSERT INTO search_fts (text, meeting_id, kind, ref_id, start) VALUES (?,?,?,?,?)",
                (t.text, mid, "transcript", tid, t.start),
            )
        for a in minutes.get("action_items", []):
            self._insert_action(mid, a)
        self._index_minutes(mid, title, minutes)
        self.db.commit()
        return mid

    def _index_minutes(self, mid: int, title: str, minutes: dict) -> None:
        self.db.execute("DELETE FROM search_fts WHERE meeting_id = ? AND kind != 'transcript'", (mid,))
        parts = [title, minutes.get("summary", "")]
        parts += [f"{t.get('topic', '')}: {t.get('discussion', '')}" for t in minutes.get("agenda", [])]
        parts += [d.get("decision", "") if isinstance(d, dict) else str(d) for d in minutes.get("decisions", [])]
        self.db.execute(
            "INSERT INTO search_fts (text, meeting_id, kind, ref_id, start) VALUES (?,?,?,?,?)",
            ("\n".join(p for p in parts if p), mid, "minutes", mid, None),
        )

    def meetings(self) -> List[dict]:
        rows = self.db.execute(
            "SELECT m.id, m.title, m.meeting_date, m.duration_sec, m.status, m.language, "
            "(SELECT COUNT(*) FROM action_items a WHERE a.meeting_id = m.id) AS n_actions, "
            "(SELECT COUNT(*) FROM action_items a WHERE a.meeting_id = m.id AND a.status IN ('open','in_progress')) AS n_open "
            "FROM meetings m ORDER BY m.meeting_date DESC, m.id DESC"
        )
        return [dict(r) for r in rows]

    def meeting(self, mid: int) -> Optional[dict]:
        r = self.db.execute("SELECT * FROM meetings WHERE id = ?", (mid,)).fetchone()
        if not r:
            return None
        m = dict(r)
        m["minutes"] = json.loads(m.pop("minutes_json") or "{}")
        m["settings"] = json.loads(m.pop("settings_json") or "{}")
        m["speakers"] = [
            {**dict(s), "centroid": _vec(s["centroid"])}
            for s in self.db.execute("SELECT * FROM meeting_speakers WHERE meeting_id = ? ORDER BY label", (mid,))
        ]
        m["turns"] = [dict(t) for t in self.db.execute("SELECT * FROM turns WHERE meeting_id = ? ORDER BY start", (mid,))]
        m["actions"] = self.actions(meeting_id=mid)
        return m

    def update_meeting(self, mid: int, **fields: Any) -> None:
        if "minutes" in fields:
            minutes = fields.pop("minutes")
            fields["minutes_json"] = json.dumps(minutes)
            title = fields.get("title") or self.db.execute("SELECT title FROM meetings WHERE id=?", (mid,)).fetchone()[0]
            self._index_minutes(mid, title, minutes)
        if fields:
            sets = ", ".join(f"{k} = ?" for k in fields)
            self.db.execute(f"UPDATE meetings SET {sets} WHERE id = ?", (*fields.values(), mid))
        self.db.commit()

    def delete_meeting(self, mid: int) -> None:
        self.db.execute("DELETE FROM search_fts WHERE meeting_id = ?", (mid,))
        self.db.execute("DELETE FROM meetings WHERE id = ?", (mid,))
        self.db.commit()

    def rename_speaker(self, mid: int, label: str, new_name: str, enroll_voice: bool = False) -> None:
        """Name a meeting speaker. Optionally (with consent) save their voiceprint so they are
        recognised automatically in future meetings. Action items owned by the old display
        name are re-assigned to the new name."""
        new_name = new_name.strip()
        row = self.db.execute(
            "SELECT display_name, centroid FROM meeting_speakers WHERE meeting_id = ? AND label = ?", (mid, label)
        ).fetchone()
        if not row or not new_name:
            return
        old = row["display_name"]
        pid = self.add_person(new_name, voice_consent=enroll_voice)
        if enroll_voice and row["centroid"] is not None:
            self.add_voiceprint(pid, _vec(row["centroid"]), source=f"meeting:{mid}")
        self.db.execute(
            "UPDATE meeting_speakers SET display_name = ?, person_id = ? WHERE meeting_id = ? AND label = ?",
            (new_name, pid, mid, label),
        )
        for a in self.db.execute("SELECT id FROM action_items WHERE meeting_id = ? AND owner = ?", (mid, old)).fetchall():
            self.update_action(a["id"], owner=new_name)
        m = self.meeting(mid)
        minutes = m["minutes"]
        for t in minutes.get("agenda", []):
            t["speakers"] = [new_name if s == old else s for s in t.get("speakers", [])]
        for d in minutes.get("decisions", []):
            if isinstance(d, dict) and d.get("made_by"):
                d["made_by"] = ", ".join(new_name if n.strip() == old else n.strip() for n in d["made_by"].split(","))
        for a in minutes.get("action_items", []):
            if a.get("owner") == old:
                a["owner"] = new_name
        self.update_meeting(mid, minutes=minutes)
        self.db.commit()

    # ------------------------------------------------------------ action items
    def _insert_action(self, mid: int, a: dict) -> int:
        now = _now()
        cur = self.db.execute(
            "INSERT INTO action_items (meeting_id, task, owner, due_date, due_text, priority, status, evidence, "
            "source_time, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (mid, a["task"], a.get("owner"), a.get("due_date"), a.get("due_text"), a.get("priority", "medium"),
             a.get("status", "open"), a.get("evidence"), a.get("source_time"), now, now),
        )
        return cur.lastrowid

    def add_action(self, mid: int, task: str, owner: str = "", due_date: str = "", priority: str = "medium") -> int:
        aid = self._insert_action(mid, {"task": task, "owner": owner or None, "due_date": due_date or None, "priority": priority})
        self.db.execute(
            "INSERT INTO action_history (action_id, at, field, old_value, new_value) VALUES (?,?,?,?,?)",
            (aid, _now(), "created", None, "manual"),
        )
        self.db.commit()
        return aid

    def actions(
        self,
        meeting_id: Optional[int] = None,
        owner: Optional[str] = None,
        status: Optional[Iterable[str]] = None,
        overdue_only: bool = False,
    ) -> List[dict]:
        q = ("SELECT a.*, m.title AS meeting_title, m.meeting_date FROM action_items a "
             "JOIN meetings m ON m.id = a.meeting_id WHERE 1=1")
        args: list = []
        if meeting_id is not None:
            q += " AND a.meeting_id = ?"
            args.append(meeting_id)
        if owner:
            q += " AND a.owner = ?"
            args.append(owner)
        if status:
            status = list(status)
            q += f" AND a.status IN ({','.join('?' * len(status))})"
            args += status
        if overdue_only:
            q += " AND a.status IN ('open','in_progress') AND a.due_date IS NOT NULL AND a.due_date < ?"
            args.append(date.today().isoformat())
        q += " ORDER BY a.due_date IS NULL, a.due_date, a.id"
        return [dict(r) for r in self.db.execute(q, args)]

    def update_action(self, action_id: int, **fields: Any) -> None:
        row = self.db.execute("SELECT * FROM action_items WHERE id = ?", (action_id,)).fetchone()
        if not row:
            raise KeyError(action_id)
        changes = {k: v for k, v in fields.items() if k in ACTION_FIELDS and (row[k] or None) != (v or None)}
        if "status" in changes and changes["status"] not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if not changes:
            return
        now = _now()
        if "status" in changes:
            changes["closed_at"] = now if changes["status"] in ("done", "cancelled") else None
        sets = ", ".join(f"{k} = ?" for k in changes)
        self.db.execute(f"UPDATE action_items SET {sets}, updated_at = ? WHERE id = ?", (*changes.values(), now, action_id))
        for k, v in changes.items():
            if k != "closed_at":
                self.db.execute(
                    "INSERT INTO action_history (action_id, at, field, old_value, new_value) VALUES (?,?,?,?,?)",
                    (action_id, now, k, row[k], v),
                )
        self.db.commit()

    def delete_action(self, action_id: int) -> None:
        self.db.execute("DELETE FROM action_items WHERE id = ?", (action_id,))
        self.db.commit()

    def action_history(self, action_id: int) -> List[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM action_history WHERE action_id = ? ORDER BY id", (action_id,))]

    def owners(self) -> List[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT owner FROM action_items WHERE owner IS NOT NULL ORDER BY owner")]

    # ------------------------------------------------------------------ search
    def search(self, query: str, limit: int = 50) -> List[dict]:
        terms = [t for t in "".join(c if c.isalnum() else " " for c in query).split() if t]
        if not terms:
            return []
        fts_q = " ".join(f'"{t}"*' for t in terms)
        rows = self.db.execute(
            "SELECT s.meeting_id, s.kind, s.ref_id, s.start, snippet(search_fts, 0, '**', '**', ' … ', 18) AS snippet, "
            "m.title, m.meeting_date, t.speaker_label FROM search_fts s JOIN meetings m ON m.id = s.meeting_id "
            "LEFT JOIN turns t ON s.kind = 'transcript' AND t.id = s.ref_id "
            "WHERE search_fts MATCH ? ORDER BY bm25(search_fts) LIMIT ?",
            (fts_q, limit),
        )
        out = []
        for r in rows:
            d = dict(r)
            if d["speaker_label"]:
                sp = self.db.execute(
                    "SELECT display_name FROM meeting_speakers WHERE meeting_id = ? AND label = ?",
                    (d["meeting_id"], d["speaker_label"]),
                ).fetchone()
                d["speaker"] = sp[0] if sp else d["speaker_label"]
            out.append(d)
        return out
