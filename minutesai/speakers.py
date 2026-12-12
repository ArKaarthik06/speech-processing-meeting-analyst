"""Speaker identification: map anonymous diarization speakers to enrolled people.

Workflow ("progressive enrollment"):
  1. A brand-new meeting is diarized -> SPEAKER_00, SPEAKER_01, ... (no prior knowledge).
  2. Each speaker's centroid voiceprint is compared with every enrolled person.
  3. The best *one-to-one* assignment is found with the Hungarian algorithm, so two meeting
     speakers can never both become "Priya". Matches below the threshold stay anonymous
     ("Guest 1", "Guest 2", ...).
  4. After the meeting, the secretary names unknown speakers in the Review screen; with
     consent, their voiceprint is saved, so next time they are recognised automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from minutesai.config import SPEAKER_MATCH_THRESHOLD
from minutesai.embeddings import l2norm


@dataclass
class SpeakerMatch:
    label: str
    person_id: Optional[int]
    name: str
    score: float


def identify(
    centroids: Dict[str, np.ndarray],
    enrolled: Sequence[Tuple[int, str, np.ndarray]],
    threshold: float = SPEAKER_MATCH_THRESHOLD,
) -> Dict[str, SpeakerMatch]:
    """``enrolled`` = [(person_id, name, voiceprint), ...]; several prints per person allowed."""
    labels = sorted(centroids)
    people: Dict[int, Tuple[str, List[np.ndarray]]] = {}
    for pid, name, emb in enrolled:
        people.setdefault(pid, (name, []))[1].append(emb)
    pids = list(people)

    result: Dict[str, SpeakerMatch] = {}
    if labels and pids:
        C = l2norm(np.stack([centroids[l] for l in labels]))
        P = l2norm(np.stack([np.mean(people[p][1], axis=0) for p in pids]))
        S = C @ P.T  # cosine similarity matrix (speakers x people)
        rows, cols = linear_sum_assignment(-S)
        for r, c in zip(rows, cols):
            if S[r, c] >= threshold:
                result[labels[r]] = SpeakerMatch(labels[r], pids[c], people[pids[c]][0], float(S[r, c]))
    guest = 0
    for lab in labels:
        if lab not in result:
            guest += 1
            result[lab] = SpeakerMatch(lab, None, f"Guest {guest}", 0.0)
    return result
