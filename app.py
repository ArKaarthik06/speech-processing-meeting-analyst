"""MinutesAI - Streamlit front-end.

    streamlit run app.py
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from minutesai.align import fmt_ts
from minutesai.asr import LANGUAGES
from minutesai.config import OUTPUTS_DIR, SAMPLE_RATE, WHISPER_MODEL
from minutesai.export import minutes_markdown, transcript_text
from minutesai.llm import CLOUD, ollama_available, resolve_provider
from minutesai.store import STATUSES, Store

st.set_page_config(page_title="MinutesAI", page_icon="📝", layout="wide")
AMI_AUDIO = Path("data/ami/audio")
WHISPER_CHOICES = ["tiny.en", "base.en", "small.en", "medium.en", "large-v3-turbo", "large-v3"]


@st.cache_resource
def get_store() -> Store:
    return Store()


@st.cache_data(show_spinner=False, max_entries=4)
def load_meeting_audio(path: str):
    from minutesai.audio import load_audio

    return load_audio(path)


store = get_store()


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📝 MinutesAI")
    st.caption("Meeting notes & action-item tracker")
    page = st.radio(
        "Go to",
        ["New meeting", "Meetings", "Action tracker", "Search", "People & voices", "Evaluation"],
        key="page",
        label_visibility="collapsed",
    )
    st.divider()
    prov = resolve_provider()
    if prov == "ollama":
        st.success("LLM: local Ollama (private)", icon="🔒")
    elif prov in CLOUD:
        st.info(f"LLM: {prov} (cloud)", icon="☁️")
    else:
        st.warning("No LLM - rule-based extraction only. Start Ollama or add an API key in .env.", icon="⚠️")
    overdue = store.actions(overdue_only=True)
    open_n = len(store.actions(status=["open", "in_progress"]))
    st.metric("Open action items", open_n, delta=f"{len(overdue)} overdue" if overdue else None, delta_color="inverse")


def goto_meeting(mid: int) -> None:
    st.session_state["meeting_id"] = mid
    st.session_state["page"] = "Meetings"


# --------------------------------------------------------------- new meeting
if page == "New meeting":
    st.header("Process a new meeting")
    c1, c2 = st.columns([3, 2])
    with c1:
        upload = st.file_uploader("Meeting recording", type=["wav", "mp3", "m4a", "mp4", "webm", "ogg", "flac", "aac"])
        samples = sorted(p.name for p in AMI_AUDIO.glob("*.wav")) if AMI_AUDIO.exists() else []
        sample = st.selectbox("…or use an AMI corpus sample", ["(none)"] + samples) if samples else "(none)"
        title = st.text_input("Title", placeholder="e.g. Department Council - December")
        mdate = st.date_input("Meeting date", value=date.today(), help="Used to turn 'by Friday' into a real date")
        attendees = st.text_area("Attendees (one per line, optional)", help="Improves name spelling and owner assignment")
        hotwords = st.text_input("Special terms (comma-separated, optional)", placeholder="NAAC, IQAC, CS3401, Dr. Lakshmi")
    with c2:
        nspk = st.number_input("Number of speakers (0 = detect automatically)", 0, 20, 0)
        lang = st.selectbox("Language", list(LANGUAGES), format_func=lambda k: LANGUAGES[k] + ("" if k == "en" else " (experimental)"))
        translate = st.checkbox("Whisper direct translation to English", value=False, disabled=lang == "en",
                                help="Only usable with large-v3. Otherwise leave off: the transcript stays in the "
                                     "original language and the LLM writes English minutes.")
        if lang != "en":
            st.caption("⚠️ Non-English support is experimental. Tamil transcription is usable but has spelling "
                       "errors; the local 7B LLM misreads Tamil, so use a cloud LLM (or a larger local model) "
                       "for the minutes.")
        wmodel = st.selectbox("Speech-recognition model", WHISPER_CHOICES, index=WHISPER_CHOICES.index(WHISPER_MODEL) if WHISPER_MODEL in WHISPER_CHOICES else 2,
                              help="Larger = more accurate but slower. small.en ≈ 4 min per 15-min meeting on an M-series Mac.")
        llm = st.selectbox("Minutes generator", ["auto", "ollama", "openrouter", "groq", "openai", "offline"])

    if st.button("Generate minutes", type="primary", disabled=upload is None and sample == "(none)"):
        from minutesai.pipeline import Options, process_meeting

        if upload is not None:
            tmp = Path(tempfile.mkdtemp()) / upload.name
            tmp.write_bytes(upload.getvalue())
            src = tmp
        else:
            src = AMI_AUDIO / sample
        opts = Options(
            title=title.strip(), meeting_date=mdate,
            attendees=[a.strip() for a in attendees.splitlines() if a.strip()],
            num_speakers=int(nspk) or None, language=lang, translate=translate,
            whisper_model=wmodel, llm_provider=None if llm == "auto" else llm,
            hotwords=[h.strip() for h in hotwords.split(",") if h.strip()],
        )
        with st.status("Processing meeting…", expanded=True) as status:
            last = st.empty()
            try:
                mid = process_meeting(src, opts, store, progress=lambda m: last.write(m))
                status.update(label="Minutes ready", state="complete")
                st.button("Open minutes →", on_click=goto_meeting, args=(mid,), type="primary")
            except Exception as exc:  # surface any failure to the user
                status.update(label="Processing failed", state="error")
                st.exception(exc)


# ------------------------------------------------------------------- meetings
elif page == "Meetings":
    meetings = store.meetings()
    if not meetings:
        st.info("No meetings yet - process one on the **New meeting** page.")
        st.stop()
    ids = [m["id"] for m in meetings]
    labels = {m["id"]: f"{m['meeting_date']} · {m['title']} ({m['n_open']} open)" for m in meetings}
    default = ids.index(st.session_state["meeting_id"]) if st.session_state.get("meeting_id") in ids else 0
    mid = st.selectbox("Meeting", ids, index=default, format_func=labels.get)
    st.session_state["meeting_id"] = mid
    m = store.meeting(mid)
    mn = m["minutes"]
    names = {s["label"]: s["display_name"] for s in m["speakers"]}

    h1, h2, h3 = st.columns([4, 1, 1])
    h1.subheader(m["title"])
    h1.caption(f"{m['meeting_date']} · {int((m['duration_sec'] or 0) // 60)} min · language: {m['language']} · "
               f"generated by {mn.get('_meta', {}).get('provider')} · status: **{m['status']}**")
    if m["status"] == "draft":
        if h2.button("Approve minutes", help="Mark as reviewed and final"):
            store.update_meeting(mid, status="final")
            st.rerun()
    else:
        if h2.button("Reopen as draft"):
            store.update_meeting(mid, status="draft")
            st.rerun()
    with h3.popover("Delete"):
        st.write("Delete this meeting, its transcript and action items?")
        if st.button("Yes, delete", type="primary"):
            store.delete_meeting(mid)
            st.session_state.pop("meeting_id", None)
            st.rerun()
    if mn.get("_meta", {}).get("warning"):
        st.warning(mn["_meta"]["warning"])

    t_min, t_spk, t_act, t_tr = st.tabs(["Minutes", "Speakers", "Action items", "Transcript"])

    with t_min:
        md = minutes_markdown(m)
        st.markdown(md)
        st.download_button("Download minutes (.md)", md, file_name=f"minutes_{m['meeting_date']}_{mid}.md")

    with t_spk:
        st.caption("Speakers are detected without knowing anyone's voice. Name them here; with the person's consent, "
                   "their voiceprint is saved so they are recognised automatically next time.")
        sugg = {s["speaker"]: s for s in mn.get("speaker_names", [])}
        audio = None
        if m.get("audio_path") and Path(m["audio_path"]).exists():
            audio = load_meeting_audio(m["audio_path"])
        for s in m["speakers"]:
            if s["label"] == "UNKNOWN":
                continue
            with st.container(border=True):
                c1, c2, c3 = st.columns([2, 3, 3])
                matched = f"recognised ({s['match_score']:.2f})" if s["person_id"] and s["match_score"] else ""
                c1.markdown(f"**{s['display_name']}**  \n{s['speaking_sec'] or 0:.0f} s speaking {matched}")
                turns = sorted((t for t in m["turns"] if t["speaker_label"] == s["label"]), key=lambda t: t["start"] - t["end"])
                if audio is not None and turns:
                    t = turns[0]
                    c2.audio(audio[int(t["start"] * SAMPLE_RATE): int(min(t["end"], t["start"] + 12) * SAMPLE_RATE)], sample_rate=SAMPLE_RATE)
                    c2.caption(f"“{t['text'][:140]}”")
                with c3.form(f"name_{s['label']}"):
                    hint = sugg.get(s["display_name"])
                    new = st.text_input("Name", value=hint["name"] if hint else s["display_name"], key=f"nm_{mid}_{s['label']}")
                    if hint:
                        st.caption(f"💡 Suggested from transcript: “{hint['evidence'][:100]}”")
                    consent = st.checkbox("Save voiceprint (person has consented)", key=f"cs_{mid}_{s['label']}")
                    if st.form_submit_button("Apply"):
                        store.rename_speaker(mid, s["label"], new, enroll_voice=consent)
                        st.rerun()

    with t_act:
        acts = store.actions(meeting_id=mid)
        people = sorted({*names.values(), *mn.get("attendees", []), *store.owners(), *[p["name"] for p in store.people()]} - {"Unknown"})
        if acts:
            df = pd.DataFrame(acts)[["id", "task", "owner", "due_date", "priority", "status", "due_text", "evidence", "source_time"]]
            df["due_date"] = pd.to_datetime(df["due_date"], errors="coerce").dt.date
            df["source_time"] = df["source_time"].map(lambda x: fmt_ts(x) if pd.notna(x) else "")
            edited = st.data_editor(
                df, hide_index=True, width="stretch", key=f"ed_{mid}",
                column_config={
                    "id": None,
                    "task": st.column_config.TextColumn("Task", width="large"),
                    "owner": st.column_config.SelectboxColumn("Owner", options=people + ["(unassigned)"]),
                    "due_date": st.column_config.DateColumn("Due"),
                    "priority": st.column_config.SelectboxColumn("Priority", options=["high", "medium", "low"]),
                    "status": st.column_config.SelectboxColumn("Status", options=list(STATUSES)),
                    "due_text": st.column_config.TextColumn("Said", disabled=True),
                    "evidence": st.column_config.TextColumn("Evidence (quote)", disabled=True, width="medium"),
                    "source_time": st.column_config.TextColumn("At", disabled=True),
                },
            )
            c1, c2 = st.columns([1, 5])
            if c1.button("Save changes", type="primary"):
                for (_, old), (_, new) in zip(df.iterrows(), edited.iterrows()):
                    owner = None if new["owner"] in (None, "(unassigned)") else new["owner"]
                    store.update_action(int(old["id"]), task=new["task"], owner=owner,
                                        due_date=new["due_date"].isoformat() if pd.notna(new["due_date"]) else None,
                                        priority=new["priority"], status=new["status"])
                st.success("Saved")
                st.rerun()
        else:
            st.info("No action items were found in this meeting.")
        with st.expander("Add an action item manually"):
            with st.form(f"add_{mid}"):
                task = st.text_input("Task")
                c1, c2, c3 = st.columns(3)
                owner = c1.selectbox("Owner", ["(unassigned)"] + people)
                due = c2.date_input("Due", value=None)
                pr = c3.selectbox("Priority", ["medium", "high", "low"])
                if st.form_submit_button("Add") and task.strip():
                    store.add_action(mid, task.strip(), "" if owner == "(unassigned)" else owner, due.isoformat() if due else "", pr)
                    st.rerun()

    with t_tr:
        q = st.text_input("Filter transcript", key=f"trq_{mid}")
        txt = transcript_text(m)
        lines = [ln for ln in txt.splitlines() if q.lower() in ln.lower()] if q else txt.splitlines()
        st.text_area("Transcript", "\n".join(lines), height=480, label_visibility="collapsed")
        st.download_button("Download transcript (.txt)", txt, file_name=f"transcript_{m['meeting_date']}_{mid}.txt")


# -------------------------------------------------------------- action tracker
elif page == "Action tracker":
    st.header("Action tracker")
    c1, c2, c3 = st.columns([2, 3, 1])
    owner = c1.selectbox("Owner", ["(everyone)"] + store.owners())
    status = c2.multiselect("Status", list(STATUSES), default=["open", "in_progress"])
    only_overdue = c3.toggle("Overdue only")
    acts = store.actions(owner=None if owner == "(everyone)" else owner, status=status or None, overdue_only=only_overdue)
    today = date.today().isoformat()
    k1, k2, k3, k4 = st.columns(4)
    all_acts = store.actions()
    k1.metric("Open", sum(a["status"] == "open" for a in all_acts))
    k2.metric("In progress", sum(a["status"] == "in_progress" for a in all_acts))
    k3.metric("Overdue", len(store.actions(overdue_only=True)))
    k4.metric("Closed", sum(a["status"] in ("done", "cancelled") for a in all_acts))
    if not acts:
        st.info("Nothing matches these filters.")
        st.stop()
    df = pd.DataFrame(acts)
    df["flag"] = df.apply(lambda r: "⚠️ overdue" if r["due_date"] and r["due_date"] < today and r["status"] in ("open", "in_progress") else "", axis=1)
    view = df[["id", "flag", "task", "owner", "due_date", "priority", "status", "meeting_title", "meeting_date"]]
    edited = st.data_editor(
        view, hide_index=True, width="stretch", key="tracker",
        disabled=["flag", "task", "owner", "due_date", "priority", "meeting_title", "meeting_date"],
        column_config={"id": None, "flag": "", "task": st.column_config.TextColumn("Task", width="large"),
                       "status": st.column_config.SelectboxColumn("Status", options=list(STATUSES)),
                       "meeting_title": "Meeting", "meeting_date": "Meeting date", "due_date": "Due"},
    )
    if st.button("Save status changes", type="primary"):
        for (_, old), (_, new) in zip(view.iterrows(), edited.iterrows()):
            if old["status"] != new["status"]:
                store.update_action(int(old["id"]), status=new["status"])
        st.rerun()
    sel = st.selectbox("History of item", df["id"], format_func=lambda i: df.loc[df["id"] == i, "task"].iloc[0][:90])
    hist = store.action_history(int(sel))
    st.dataframe(pd.DataFrame(hist)[["at", "field", "old_value", "new_value"]] if hist else pd.DataFrame(), hide_index=True)
    st.download_button("Export (.csv)", df.drop(columns=["flag"]).to_csv(index=False), file_name="action_items.csv")


# ---------------------------------------------------------------------- search
elif page == "Search":
    st.header("Search all meetings")
    q = st.text_input("Search transcripts and minutes", placeholder="e.g. lab budget, timetable, NAAC")
    if q:
        hits = store.search(q)
        st.caption(f"{len(hits)} result(s)")
        for h in hits:
            with st.container(border=True):
                where = f"at {fmt_ts(h['start'])} · {h.get('speaker', '')}" if h["kind"] == "transcript" else "in minutes"
                st.markdown(f"**{h['title']}** · {h['meeting_date']} · {where}")
                st.markdown(h["snippet"])
                st.button("Open meeting", key=f"open_{h['kind']}_{h['ref_id']}", on_click=goto_meeting, args=(h["meeting_id"],))


# --------------------------------------------------------------------- people
elif page == "People & voices":
    st.header("People & voiceprints")
    st.caption("Voiceprints are biometric data. Store them only with consent; 'Forget voice' deletes them "
               "(the person's action items are kept).")
    people = store.people()
    if people:
        for p in people:
            c1, c2, c3 = st.columns([4, 1, 1])
            c1.markdown(f"**{p['name']}** · {p['n_voiceprints']} voiceprint(s) · consent: {'yes' if p['voice_consent'] else 'no'}")
            if p["n_voiceprints"] and c2.button("Forget voice", key=f"fv{p['id']}"):
                store.forget_voice(p["id"])
                st.rerun()
            if c3.button("Delete", key=f"dp{p['id']}"):
                store.delete_person(p["id"])
                st.rerun()
    else:
        st.info("No people yet. Name speakers in a meeting's **Speakers** tab, or enroll someone below.")
    st.subheader("Enroll from a voice sample")
    with st.form("enroll"):
        name = st.text_input("Name")
        f = st.file_uploader("10-30 s of the person speaking alone", type=["wav", "mp3", "m4a", "mp4", "webm", "ogg", "flac"])
        consent = st.checkbox("The person has consented to storing their voiceprint")
        if st.form_submit_button("Enroll") and name.strip() and f and consent:
            from minutesai.audio import load_audio, speech_regions
            from minutesai.embeddings import embed_audio

            tmp = Path(tempfile.mkdtemp()) / f.name
            tmp.write_bytes(f.getvalue())
            a = load_audio(tmp)
            regs = speech_regions(a)
            import numpy as np

            voiced = np.concatenate([a[int(r.start * SAMPLE_RATE): int(r.end * SAMPLE_RATE)] for r in regs]) if regs else a
            if len(voiced) < 5 * SAMPLE_RATE:
                st.error("Need at least 5 s of speech.")
            else:
                pid = store.add_person(name, voice_consent=True)
                store.add_voiceprint(pid, embed_audio(voiced), source=f"upload:{f.name}")
                st.success(f"Enrolled {name}")
                st.rerun()


# ----------------------------------------------------------------- evaluation
elif page == "Evaluation":
    st.header("Evaluation on the AMI Meeting Corpus")
    rep = OUTPUTS_DIR / "ami_eval.md"
    if rep.exists():
        st.markdown(rep.read_text())
    else:
        st.info("Run `python scripts/evaluate_ami.py` to produce the report.")
