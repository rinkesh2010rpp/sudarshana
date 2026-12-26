"""Validate page structure and relationships without changing pages."""
from pathlib import Path

from .index import KNOWLEDGE_TITLE_MAX_CHARS
from .models import KnowledgePage

KNOWLEDGE_PAGE_MAX_BYTES = 1024
KNOWLEDGE_RELATED_MAX = 5


def lint_pages(records: list[KnowledgePage]) -> tuple[dict[str, KnowledgePage], list[str]]:
    pages = {}
    issues = []
    for page in records:
        rel = page["rel"]
        slug = Path(rel).stem
        if slug in pages:
            issues.append(f"{rel}: slug also used by {pages[slug]['rel']}")
        pages[slug] = page

    inbound = {slug: 0 for slug in pages}
    for slug, page in pages.items():
        rel = page["rel"]
        if not page["title"]:
            issues.append(f"{rel}: no '# ' title line")
        elif len(page["title"]) > KNOWLEDGE_TITLE_MAX_CHARS:
            issues.append(f"{rel}: title {len(page['title'])} chars (limit {KNOWLEDGE_TITLE_MAX_CHARS})")
        if page["bytes"] > KNOWLEDGE_PAGE_MAX_BYTES:
            issues.append(f"{rel}: {page['bytes']} bytes (limit {KNOWLEDGE_PAGE_MAX_BYTES})")
        for h in page["history"]:
            issues.append(f"{rel}: change history in body ('{h}') — schema: use an operation, not a note")
        if page["added"] and not page["added_ok"]:
            issues.append(f"{rel}: Added line '{page['added'][:48]}' — want 'YYYY-MM-DD · Updated: YYYY-MM-DD'")
        if not page["evidence"]:
            issues.append(f"{rel}: no 'Evidence:' line")
        if not page["added"]:
            issues.append(f"{rel}: no 'Added:' line")
        if len(page["related"]) > KNOWLEDGE_RELATED_MAX:
            issues.append(f"{rel}: {len(page['related'])} Related links (limit {KNOWLEDGE_RELATED_MAX})")
        for r in page["related"]:
            if r in pages:
                inbound[r] += 1
            else:
                issues.append(f"{rel}: Related -> '{r}' (no such page)")
        if page["superseded_by"] and page["superseded_by"] not in pages:
            issues.append(f"{rel}: Superseded-by -> '{page['superseded_by']}' (no such page)")
    for slug, n in inbound.items():
        if n == 0 and not pages[slug]["superseded_by"]:
            issues.append(f"{pages[slug]['rel']}: orphan (no page lists it in Related)")
    return pages, sorted(issues)
