"""Download AMI Meeting Corpus audio + references.

Examples:
    python scripts/download_ami.py                      # 4 test meetings (quick start, ~150 MB)
    python scripts/download_ami.py --subset test --all  # full 16-meeting test set (~600 MB)
    python scripts/download_ami.py --meetings ES2004a IS1009a
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from minutesai import ami  # noqa: E402

QUICK = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]  # one per recording site/scenario family


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="test", choices=ami.SUBSETS)
    ap.add_argument("--all", action="store_true", help="download every meeting in the subset")
    ap.add_argument("--meetings", nargs="*")
    args = ap.parse_args()

    print("Annotations (words + summaries)...", flush=True)
    ami.download_annotations()
    meetings = args.meetings or (ami.meeting_list(args.subset) if args.all else QUICK)
    for i, m in enumerate(meetings, 1):
        print(f"[{i}/{len(meetings)}] {m}", flush=True)
        ami.download_meeting(m, args.subset)
    print(f"Done -> {ami.AMI_DIR}")


if __name__ == "__main__":
    main()
