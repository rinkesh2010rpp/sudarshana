"""
Show who has reached the A2A endpoint: counts by ?src= source (untagged
visits by country), then the latest visits. Reads the visit files on the
sudarshana-a2a-visits Volume with your Modal login, or with --local the
server runtime's folder (<SUDARSHANA_DATA>/a2a-visits/); changes nothing.

Usage:
    python scripts/a2a_visits.py              # counts and the latest 20
    python scripts/a2a_visits.py --recent 50  # counts and the latest 50
    python scripts/a2a_visits.py --day 2026-12-23   # one UTC day only
    python scripts/a2a_visits.py --json       # every visit, as JSON lines
    python scripts/a2a_visits.py --local      # the server runtime's folder
    python scripts/a2a_visits.py --local ./visits   # another folder
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from sudarshana.interfaces.a2a.visits import (  # noqa: E402
    A2A_VISITS_VOLUME_NAME,
    load_visits,
    local_visits_dir,
    read_dir,
    report,
)


def from_volume(day: str) -> list[dict]:
    import modal

    volume = modal.Volume.from_name(A2A_VISITS_VOLUME_NAME, version=2)
    entries = volume.listdir(f"/{day}" if day else "/", recursive=True)
    paths = [e.path for e in entries if e.path.endswith(".json")]
    return load_visits(b"".join(volume.read_file(p)) for p in paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--recent", type=int, default=20, help="how many of the latest visits to list")
    parser.add_argument("--day", default="", help="only this UTC day, as YYYY-MM-DD")
    parser.add_argument("--json", action="store_true", help="print every visit as a JSON line instead")
    parser.add_argument(
        "--local", nargs="?", const="", default=None, metavar="DIR",
        help="read a local folder instead of the Volume (default: <SUDARSHANA_DATA>/a2a-visits)",
    )
    args = parser.parse_args()

    if args.local is None:
        visits = from_volume(args.day)
    else:
        visits = read_dir(args.local or local_visits_dir(), args.day)
    if args.json:
        for visit in visits:
            print(json.dumps(visit))
    else:
        print(report(visits, recent=args.recent))


if __name__ == "__main__":
    main()
