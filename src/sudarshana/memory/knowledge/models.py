"""The Markdown representation shared by all knowledge checks."""
from pathlib import Path
from typing import TypedDict

# In index order: decisions first, so standing rules are the first thing read.
KNOWLEDGE_TYPES = ("decisions", "concepts", "system", "built", "lessons")
# The knowledge-management skill keeps change history out of page bodies — "★ CORRECTED",
# "EXTENDED", "SUPERSEDED" notes, or "fixed 12-15:". History belongs in log.md
# and the day's log; a page states only what is true now, and an UPDATE bumps
# its Updated date. Found only by reading a page against the spec (12-15 14:0x).
# Markers match as whole words: "UNCORRECTED" and "EXTENDED_THINKING" carry the
# letters and say nothing about the page's history. A check that fires on
# correct prose is worse than one that misses — it teaches you to skim its FAIL.
KNOWLEDGE_HISTORY_WORD_MARKERS = ("CORRECTED", "EXTENDED", "SUPERSEDED")
KNOWLEDGE_HISTORY_SYMBOL_MARKERS = ("★",)
KNOWLEDGE_HISTORY_WORD_PATTERN = r"\b(?:" + "|".join(KNOWLEDGE_HISTORY_WORD_MARKERS) + r")\b"
KNOWLEDGE_HISTORY_VERB_WORDS = r"fixed|corrected|amended|edited|changed"
# "fixed 12-15:" is a note about the page's past; "fixed 3-5 times" is a count.
# The verb only counts when a date-shaped token follows it, and the token is
# then checked against the calendar: a full YYYY-MM-DD must be a real date, and
# a bare M-D is read as a date when the calendar leaves one reading (no month
# 15) or when the writer punctuated it as a note ("fixed 12-08:") — 3-5 stands
# alone in neither, which is exactly the shape of a count range.
KNOWLEDGE_HISTORY_VERB_PATTERN = (
    r"\b(?:" + KNOWLEDGE_HISTORY_VERB_WORDS + r")\s+((?:\d{4}-)?\d{1,2}-\d{1,2})\b"
)
# The token ends a note phrase when one of these follows it directly.
KNOWLEDGE_HISTORY_NOTE_PUNCT = ":—–,(;"
# Both dates live on one line in the schema's own shape — "Added: YYYY-MM-DD ·
# Updated: YYYY-MM-DD" — so a line-anchored "^Updated:" check would call all 220
# pages broken. Read the spec's example, not the field name.
KNOWLEDGE_ADDED_PATTERN = r"\d{4}-\d{2}-\d{2} · Updated: \d{4}-\d{2}-\d{2}"


class KnowledgePage(TypedDict):
    rel: str
    type: str
    title: str
    evidence: str
    related: list[str]
    added: str
    added_ok: bool
    superseded_by: str
    history: list[str]
    bytes: int
    text: str


def _history_date_token(token: str, after: str = "") -> str:
    """The token when "verb + token" reads as a dated note, else "".

    A full YYYY-MM-DD qualifies once it is a calendar date. A bare M-D also has
    to be readable as a date and not as a count: "12-15" can only be a date (no
    month 15), and "12-08" counts because the writer ended the phrase with a
    colon or comma right after it. "3-5" is read either way round — 3 March or
    5 March — and stands bare before a noun ("times", "files"), which is how a
    count range is written. A missed note costs one read-through; a FAIL on
    correct prose costs the check its authority.
    """
    parts = token.split("-")
    try:
        if len(parts) == 3:
            _year, month, day = (int(p) for p in parts)
        else:
            month, day = (int(p) for p in parts)
    except ValueError:
        return ""
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return ""
    if len(parts) == 2 and day <= 12 and after not in KNOWLEDGE_HISTORY_NOTE_PUNCT:
        return ""
    return token


def _parse_knowledge_page(path: str | Path) -> KnowledgePage:
    """Pull the schema-v2 fields out of one page. Tolerant of v1 pages: any
    field that isn't there comes back empty and shows up in lint.md."""
    import re

    with open(path, encoding="utf-8") as f:
        text = f.read()
    path = Path(path)
    page: KnowledgePage = {
        "rel": f"{path.parent.name}/{path.name}", "type": path.parent.name,
        "text": text, "bytes": len(text.encode("utf-8")), "added_ok": False,
        "title": "", "evidence": "", "related": [], "added": "", "superseded_by": "", "history": [],
    }
    fields = ("Evidence:", "Related:", "Added:", "Updated:", "Superseded-by:")
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith("# ") and not s.startswith(fields):
            page["history"].extend(k for k in KNOWLEDGE_HISTORY_SYMBOL_MARKERS if k in s)
            page["history"].extend(m.group(0) for m in re.finditer(KNOWLEDGE_HISTORY_WORD_PATTERN, s))
            for m in re.finditer(KNOWLEDGE_HISTORY_VERB_PATTERN, s, re.I):
                if _history_date_token(m.group(1), s[m.end():m.end() + 1]):
                    page["history"].append(m.group(0))
        if not page["title"] and s.startswith("# "):
            page["title"] = s[2:].strip()
        elif s.startswith("Evidence:"):
            evidence = s[len("Evidence:"):].strip()
            if evidence:
                page["evidence"] = ", ".join(filter(None, (page["evidence"], evidence)))
        elif s.startswith("Related:"):
            page["related"] = [r.strip() for r in s[len("Related:"):].split(",") if r.strip()]
        elif s.startswith("Added:"):
            page["added"] = s[len("Added:"):].strip()
        elif s.startswith("Superseded-by:"):
            m = re.match(r"([\w-]+)", s[len("Superseded-by:"):].strip())
            page["superseded_by"] = m.group(1) if m else ""
    page["added_ok"] = bool(re.fullmatch(KNOWLEDGE_ADDED_PATTERN, page["added"]))
    return page


def page_paths(root: Path) -> list[Path]:
    return sorted(p for category in KNOWLEDGE_TYPES for p in (root / category).glob("*.md"))
