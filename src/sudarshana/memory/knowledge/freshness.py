"""Check knowledge references against local origin/main, tools and gateway sources."""
from pathlib import Path
import re
import subprocess

from .models import KnowledgePage

EXT = re.compile(r"`([^`\n]*?\.(?:md|py|jsx|js|sh|json|db|html|css))`")
EXT_TAIL = re.compile(r".*\.(?:md|py|jsx|js|sh|json|db|html|css)$")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8",
        errors="replace", timeout=15, check=True,
    )
    return result.stdout


def source_snapshot(data: Path) -> tuple[set[str], str]:
    repo = data / "sudarshana"
    revision = _git(repo, "rev-parse", "--verify", "origin/main^{commit}").strip()
    paths = set(_git(repo, "ls-tree", "-r", "--name-only", revision, "--", "src").splitlines())
    python = sorted(p for p in paths if p.endswith(".py"))
    if not python:
        raise ValueError("origin/main contains no Python sources under src/")
    # A single git process reads the pinned revision without switching branches.
    source = _git(repo, "show", *(f"{revision}:{p}" for p in python))
    if not source:
        raise ValueError("empty source snapshot")
    gateway = data / "sudarshana-gateway" / "src"
    files = list((data / "tools").glob("*.py"))
    files.extend(p for p in gateway.rglob("*") if p.suffix in {".js", ".jsx"} and p.is_file())
    return paths, "\n".join([source, *(p.read_text(encoding="utf-8", errors="replace") for p in files)])


def resolves(token: str, data: Path, paths: set[str]) -> bool:
    path = token.removeprefix("/data/")
    if ".." in Path(path).parts or Path(path).is_absolute():
        return False
    source = path.removeprefix("sudarshana/") if path.startswith("sudarshana/src/") else path
    if source.startswith("src/sudarshana/"):
        return source in paths
    if path in paths or f"src/{path}" in paths:
        return True
    gateway = data / "sudarshana-gateway"
    return any((base / path).exists() for base in (
        data, data / "memory", data / "memory/knowledge", data / "sudarshana", gateway, gateway / "src",
    ))


def citations(page: KnowledgePage):
    """Evidence paths need no backticks and may have a date or locator."""
    yield from EXT.findall(page["text"])
    for part in page["evidence"].split(","):
        words = part.strip().strip("`").split()
        if words and EXT_TAIL.match(words[0]):
            yield words[0]


def file_tokens(page: KnowledgePage):
    for tok in citations(page):
        # A backticked command may end in a file path. Ignore routes and patterns.
        token = tok.strip().rstrip(",;:)").split()[-1]
        if "/" not in token or token.startswith(("http", "www.", ".")):
            continue
        if token.startswith("/") and not token.startswith("/data/"):
            continue
        if any(c in token for c in "*?[<") or "..." in token:
            continue
        yield token


# Names that legitimately never appear in my source because they belong to an
# external protocol or another system. Each one is a judgement, so it lives
# here with its reason rather than being silently filtered by shape.
FOREIGN = {
    "accepted_output_modes": "A2A wire field (system/a2a-legacy-server-wire-requirements.md)",
    "recoverSession": "netlify-identity-widget's own API, called through the dependency, not written by me "
                      "(node_modules/netlify-identity-widget/build/netlify-identity-widget.js)",
    "min_containers": "Modal decorator knob, documented not used — "
                      "src/sudarshana/infra/runtime/modal/app.py sets only `scaledown_window=120`",
    "buffer_containers": "Modal decorator knob, documented not used — "
                         "src/sudarshana/infra/runtime/modal/app.py sets only `scaledown_window=120`",
    "edit_file": "the harness's own file tool, not my repo — a page names it as the right way to edit /data",
    "write_file": "the harness's own file tool, not my repo — a page names it as the right way to edit /data",
}


def check_references(pages: list[KnowledgePage], data: Path) -> list[str]:
    paths, source = source_snapshot(data)
    snake = re.compile(r"`(_?[a-z][a-z0-9]*(?:_[a-z0-9]+)+)`")
    call = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{3,})\(\)`")
    issues = []
    for page in pages:
        text = page["text"]
        for token in sorted(set(file_tokens(page))):
            if not resolves(token, data, paths):
                issues.append(f"{page['rel']}: missing path {token}")
        for name in sorted(set(snake.findall(text)) | set(call.findall(text))):
            if name not in FOREIGN and name not in source:
                issues.append(f"{page['rel']}: missing identifier {name}")
    return issues


if __name__ == "__main__":
    from . import refresh_references
    raise SystemExit(refresh_references(force=True))
