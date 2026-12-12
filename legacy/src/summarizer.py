"""
src/summarizer.py — Post-Meeting LLM Summarization & Structured Analysis
======================================================================

Functions Defined in This File:
- `_build_user_prompt(transcript_text, analytics)`: Combines speaking stats and transcript into an LLM prompt.
- `summarize_meeting(transcript_text, analytics, provider="auto", model=None)`: Calls OpenRouter, Groq, OpenAI, Ollama, or fallback.
- `_safe_parse_json(raw)`: Strips markdown fences and safely parses JSON returned by an LLM.
- `_local_fallback_analysis(transcript_text, analytics)`: Deterministic offline summary if no LLM key is configured.

Key External Libraries Used:
- `openrouter.OpenRouter`, `groq.Groq`, `openai.OpenAI` (also used for Ollama's OpenAI-compatible endpoint), `python-dotenv`, `json`.

Step-by-Step Execution Flow:
1. Prompt Construction (`_build_user_prompt`):
   - Format speaking participation JSON (`speaking_time_sec`, `share_percent`, `wpm`) alongside the speaker-labeled transcript.
2. Provider Resolution (`summarize_meeting`):
   - Reload `.env` (`load_dotenv(override=True)`) so newly added API keys take effect immediately.
   - In `"auto"` mode, check environment variables in order: `OPENROUTER_API_KEY` -> `GROQ_API_KEY` -> `OPENAI_API_KEY` -> `OLLAMA_BASE_URL` -> offline fallback.
3. Structured Inference:
   - For OpenRouter, open `with OpenRouter(api_key=...) as client:` and call `client.chat.send(model="openai/gpt-4o-mini", messages=...)`.
   - Ask for JSON keys: `executive_summary`, `key_topics`, `decisions`, `action_items`, `meeting_dynamics`.
   - Parse and return the structured analysis together with the provider name and exact prompt sent.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

from dotenv import dotenv_values, load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are an AI Meeting Analyst.
Given a speaker-attributed meeting transcript and speaking analytics, produce a concise, structured JSON analysis with the following keys:
- "executive_summary": 2-4 sentences summarizing the meeting.
- "key_topics": list of short strings naming main topics discussed.
- "decisions": list of concrete decisions made (empty list if none).
- "action_items": list of objects {"owner": speaker_name, "task": description}.
- "meeting_dynamics": 1-2 sentences analyzing speaker balance and tone.
Return ONLY valid JSON."""


def _build_user_prompt(transcript_text: str, analytics: Dict[str, dict]) -> str:
    return (
        "### Speaking Participation Analytics\n"
        f"{json.dumps(analytics, indent=2)}\n\n"
        "### Speaker-Attributed Transcript\n"
        f"{transcript_text or '(No speech transcribed)'}\n"
    )


def summarize_meeting(
    transcript_text: str,
    analytics: Dict[str, dict],
    provider: str = "auto",
    model: Optional[str] = None,
) -> dict:
    """Send transcript + analytics to an LLM (OpenRouter, Groq, OpenAI, Ollama) or local fallback."""
    for env_k, env_v in dotenv_values().items():
        if env_v:
            os.environ[env_k] = env_v
    user_prompt = _build_user_prompt(transcript_text, analytics)

    if provider == "auto":
        if os.getenv("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.getenv("GROQ_API_KEY"):
            provider = "groq"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        elif os.getenv("OLLAMA_BASE_URL"):
            provider = "ollama"
        else:
            provider = "local_fallback"

    # For very long transcripts (e.g., 1-hour podcasts), use chunked map-reduce summarization
    # so each request stays comfortably within token/credit limits.
    if len(transcript_text) > 10000 and provider != "local_fallback":
        return _summarize_chunked(
            transcript_text=transcript_text,
            analytics=analytics,
            provider=provider,
            model=model,
        )

    return _summarize_single(
        user_prompt=user_prompt,
        transcript_text=transcript_text,
        analytics=analytics,
        provider=provider,
        model=model,
    )


def _summarize_chunked(
    transcript_text: str,
    analytics: Dict[str, dict],
    provider: str,
    model: Optional[str] = None,
    max_chunk_chars: int = 8500,
) -> dict:
    """Map-reduce summarization for long recordings (e.g., 1-hour meetings/podcasts)."""
    lines = transcript_text.splitlines()
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for ln in lines:
        if buf and buf_len + len(ln) + 1 > max_chunk_chars:
            chunks.append("\n".join(buf))
            buf = [ln]
            buf_len = len(ln)
        else:
            buf.append(ln)
            buf_len += len(ln) + 1
    if buf:
        chunks.append("\n".join(buf))

    chunk_notes: list[str] = []
    last_provider = provider
    for idx, ch in enumerate(chunks, start=1):
        ch_prompt = (
            f"Part {idx}/{len(chunks)} of a long transcript.\n"
            "Summarize key points, topics, speakers, decisions, and action items concisely in JSON.\n\n"
            f"{ch}"
        )
        res = _summarize_single(
            user_prompt=ch_prompt,
            transcript_text=ch,
            analytics=analytics,
            provider=provider,
            model=model,
            max_tokens=380,
        )
        last_provider = res["provider"]
        if res.get("warning"):
            return res
        chunk_notes.append(f"Part {idx}: {json.dumps(res['analysis'])}")

    reduce_prompt = (
        "### Speaking Participation Analytics\n"
        f"{json.dumps(analytics, indent=2)}\n\n"
        "### Part-by-Part Meeting Notes\n"
        + "\n".join(chunk_notes)
    )
    final_res = _summarize_single(
        user_prompt=reduce_prompt,
        transcript_text=transcript_text,
        analytics=analytics,
        provider=provider,
        model=model,
        max_tokens=900,
    )
    final_res["chunks_processed"] = len(chunks)
    if not final_res.get("provider"):
        final_res["provider"] = last_provider
    return final_res


def _summarize_single(
    user_prompt: str,
    transcript_text: str,
    analytics: Dict[str, dict],
    provider: str,
    model: Optional[str] = None,
    max_tokens: int = 1024,
) -> dict:
    """Execute a single structured LLM summarization call."""
    if provider == "openrouter":
        from openrouter import OpenRouter

        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            return {
                "provider": "local_extractive_fallback",
                "analysis": _local_fallback_analysis(transcript_text, analytics),
                "prompt_sent": user_prompt,
                "warning": "OPENROUTER_API_KEY is empty in .env; used offline fallback.",
            }
        chosen_model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        try:
            with OpenRouter(api_key=api_key) as client:
                resp = client.chat.send(
                    model=chosen_model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
            raw = resp.choices[0].message.content or "{}"
            return {
                "provider": f"openrouter:{chosen_model}",
                "analysis": _safe_parse_json(raw),
                "prompt_sent": user_prompt,
            }
        except Exception as exc:
            return {
                "provider": "local_extractive_fallback",
                "analysis": _local_fallback_analysis(transcript_text, analytics),
                "prompt_sent": user_prompt,
                "warning": f"OpenRouter request failed ({exc}); used offline fallback.",
            }

    if provider == "groq":
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        chosen_model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        resp = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return {
            "provider": f"groq:{chosen_model}",
            "analysis": json.loads(resp.choices[0].message.content),
            "prompt_sent": user_prompt,
        }

    if provider in {"openai", "ollama"}:
        from openai import OpenAI

        if provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            client = OpenAI(base_url=base_url, api_key="ollama")
            chosen_model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
        else:
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            chosen_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        resp = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        raw = resp.choices[0].message.content or "{}"
        parsed = _safe_parse_json(raw)
        return {
            "provider": f"{provider}:{chosen_model}",
            "analysis": parsed,
            "prompt_sent": user_prompt,
        }

    # Deterministic offline fallback so pipeline runs end-to-end without API keys
    return {
        "provider": "local_extractive_fallback",
        "analysis": _local_fallback_analysis(transcript_text, analytics),
        "prompt_sent": user_prompt,
    }


def _safe_parse_json(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"executive_summary": raw, "key_topics": [], "decisions": [], "action_items": [], "meeting_dynamics": ""}


def _local_fallback_analysis(transcript_text: str, analytics: Dict[str, dict]) -> dict:
    """TF-IDF extractive summarization fallback when no LLM API credits/keys are available."""
    import re
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    lines = [ln.strip() for ln in transcript_text.splitlines() if ln.strip()]
    speakers = list(analytics.keys())
    dominant = (
        max(analytics.items(), key=lambda kv: kv[1].get("speaking_time_sec", 0.0))[0]
        if analytics
        else "N/A"
    )
    if not lines:
        return {
            "executive_summary": "No spoken content was detected for summarization.",
            "key_topics": [],
            "decisions": [],
            "action_items": [],
            "meeting_dynamics": "",
        }

    # Strip "[timestamp] Speaker: " prefix to analyze pure spoken sentences
    utterances: list[tuple[str, str]] = []
    for ln in lines:
        m = re.match(r"^\[[^\]]+\]\s*([^:]+):\s*(.+)$", ln)
        if m:
            utterances.append((m.group(1).strip(), m.group(2).strip()))
        else:
            utterances.append(("Speaker", ln))

    sentences: list[tuple[int, str, str]] = []
    for spk, text in utterances:
        for sent in re.split(r"(?<=[.!?])\s+", text):
            s = sent.strip()
            if 6 <= len(s.split()) <= 45:
                sentences.append((len(sentences), spk, s))

    exec_summary = (
        f"Transcribed {len(lines)} speaker turn(s) across {len(speakers)} speaker cluster(s)."
    )
    key_topics: list[str] = []
    action_items: list[dict] = []

    if len(sentences) >= 3:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        spoken_fillers = {
            "know", "like", "just", "really", "actually", "right", "okay", "yeah", "say",
            "said", "people", "thing", "things", "going", "want", "think", "got", "don",
            "ll", "ve", "re", "didn", "doesn", "isn", "let", "lot", "way", "look", "tell",
            "mean", "kind", "good", "great", "come", "make", "need", "time", "today", "one",
            "two", "three", "four", "five", "10", "20", "30", "percent",
        }
        stop_words = list(ENGLISH_STOP_WORDS | spoken_fillers)
        sent_texts = [s[2] for s in sentences]
        vec = TfidfVectorizer(
            stop_words=stop_words,
            ngram_range=(1, 2),
            max_features=400,
            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        )
        tfidf = vec.fit_transform(sent_texts)
        centroid = np.asarray(tfidf.mean(axis=0)).reshape(1, -1)
        scores = np.asarray(tfidf @ centroid.T).reshape(-1)

        # Pick top 5 diverse sentences by TF-IDF centrality, preserving chronological order
        top_idx = sorted(np.argsort(scores)[-5:].tolist())
        exec_summary = " ".join(sentences[i][2] for i in top_idx)

        # Extract top key phrases from document-level TF-IDF weights
        terms = vec.get_feature_names_out()
        mean_weights = np.asarray(tfidf.mean(axis=0)).reshape(-1)
        ranked_terms = [terms[i] for i in np.argsort(mean_weights)[::-1]]
        seen_words: set[str] = set()
        for t in ranked_terms:
            if len(key_topics) >= 10:
                break
            if any(w in seen_words for w in t.split()):
                continue
            seen_words.update(t.split())
            key_topics.append(t)

        # Heuristic action/takeaway sentences
        for _, spk, s in sentences:
            low = s.lower()
            if any(kw in low for kw in ("you should", "we need to", "have to", "invest in", "make sure")):
                action_items.append({"owner": spk, "task": s})
                if len(action_items) >= 5:
                    break

    return {
        "executive_summary": exec_summary,
        "key_topics": key_topics,
        "decisions": [],
        "action_items": action_items,
        "meeting_dynamics": (
            f"Primary speaker by duration: {dominant} ({analytics[dominant]['share_percent']}% share, "
            f"{analytics[dominant]['words']} words at {analytics[dominant]['wpm']} WPM)."
            if dominant in analytics
            else ""
        ),
    }
