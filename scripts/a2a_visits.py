"""
Show who has reached the A2A endpoint: counts by ?src= source (untagged
visits by country), then the latest visits. Reads the sudarshana-a2a-visits
Dict with your Modal login; changes nothing.

Usage:
    python scripts/a2a_visits.py              # counts and the latest 20
    python scripts/a2a_visits.py --recent 50  # counts and the latest 50
    python scripts/a2a_visits.py --json       # every visit, as JSON lines
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from sudarshana.infra.storage.modal.kv import modal_kv  # noqa: E402
from sudarshana.interfaces.a2a.visits import A2A_VISITS_DICT_NAME, all_visits, report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--recent", type=int, default=20, help="how many of the latest visits to list")
    parser.add_argument("--json", action="store_true", help="print every visit as a JSON line instead")
    args = parser.parse_args()

    visits = all_visits(modal_kv(A2A_VISITS_DICT_NAME))
    if args.json:
        for visit in visits:
            print(json.dumps(visit))
    else:
        print(report(visits, recent=args.recent))


if __name__ == "__main__":
    main()
