"""Check cited files against the runtime's local filesystem."""
from pathlib import Path
import re

from .models import KnowledgePage

EXT = re.compile(r"`([^`\n]*?\.(?:md|py|jsx|js|sh|json|db|html|css))`")
EXT_TAIL = re.compile(r".*\.(?:md|py|jsx|js|sh|json|db|html|css)$")


def resolves(token: str, data: Path) -> bool:
    path = Path(token.removeprefix("/data/"))
    if ".." in path.parts or path.anchor:
        return False
    if token.startswith("/data/"):
        return (data / path).is_file()
    app = data / "sudarshana"
    gateway = data / "sudarshana-gateway"
    return any((base / path).is_file() for base in (
        data, data / "memory", data / "memory/knowledge",
        app, app / "src", gateway, gateway / "src",
    ))


def citations(page: KnowledgePage):
    """Evidence paths need no backticks and may have a date or locator."""
    for match in EXT.findall(page["text"]):
        # Bare names in prose are ambiguous. Explicit evidence can name decisions.md.
        if "/" in match.split()[-1]:
            yield match
    for part in page["evidence"].split(","):
        words = part.strip().strip("`").split()
        if words and EXT_TAIL.match(words[0]):
            yield words[0]


def file_tokens(page: KnowledgePage):
    for tok in citations(page):
        # A backticked command may end in a file path. Ignore routes and patterns.
        token = tok.strip().rstrip(",;:)").split()[-1]
        if token.startswith(("http://", "https://", "www.", "../")):
            continue
        if token.startswith("/") and not token.startswith("/data/"):
            continue
        if any(c in token for c in "*?[<") or "..." in token:
            continue
        yield token


def check_references(pages: list[KnowledgePage], data: Path) -> list[str]:
    return [
        f"{page['rel']}: missing path {token}"
        for page in pages
        for token in sorted(set(file_tokens(page)))
        if not resolves(token, data)
    ]


if __name__ == "__main__":
    from . import refresh_references
    raise SystemExit(refresh_references(force=True))
