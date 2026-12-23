"""
Show who has reached the A2A endpoint: counts by ?src= source (untagged
visits by country), then the latest visits. Reads the visit files on the
sudarshana-a2a-visits Volume with your Modal login; changes nothing.

Usage:
    python scripts/a2a_visits.py              # counts and the latest 20
    python scripts/a2a_visits.py --recent 50  # counts and the latest 50
    python scripts/a2a_visits.py --day 2026-12-23   # one UTC day only
    python scripts/a2a_visits.py --json       # every visit, as JSON lines
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import modal  # noqa: E402

from sudarshana.interfaces.a2a.visits import A2A_VISITS_VOLUME_NAME, load_visits, report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--recent", type=int, default=20, help="how many of the latest visits to list")
    parser.add_argument("--day", default="", help="only this UTC day, as YYYY-MM-DD")
    parser.add_argument("--json", action="store_true", help="print every visit as a JSON line instead")
    args = parser.parse_args()

    volume = modal.Volume.from_name(A2A_VISITS_VOLUME_NAME, version=2)
    entries = volume.listdir(f"/{args.day}" if args.day else "/", recursive=True)
    paths = [e.path for e in entries if e.path.endswith(".json")]
    visits = load_visits(b"".join(volume.read_file(p)) for p in paths)
    if args.json:
        for visit in visits:
            print(json.dumps(visit))
    else:
        print(report(visits, recent=args.recent))


if __name__ == "__main__":
    main()
