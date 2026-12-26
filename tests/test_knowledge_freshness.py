"""Exercise the scheduled and manual checks against disposable local data."""
from datetime import datetime, timezone
import subprocess

import pytest

from sudarshana.memory import knowledge
from sudarshana.memory.knowledge import freshness


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "memory/knowledge"
    (folder / "concepts").mkdir(parents=True)
    (folder / "concepts/test.md").write_text(
        "# Test claim\n\nUse `run_job()` and `missing_token`.\n"
        "Evidence: logs/missing.md (12-25), src/sudarshana/job.py\n"
        "Added: 2026-12-24 · Updated: 2026-12-24\n", encoding="utf-8",
    )
    monkeypatch.setattr(knowledge, "KNOWLEDGE_DIR", str(folder))
    monkeypatch.setattr(knowledge, "OWNER_TIMEZONE", "UTC")
    return folder


def test_scan_uses_origin_main_and_local_tools(root, tmp_path):
    repo = tmp_path / "sudarshana"
    src = repo / "src/sudarshana"
    src.mkdir(parents=True)
    (src / "job.py").write_text("def run_job(): pass")
    (src / "other.py").write_text("another_name = 1")

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init")
    git("add", "src")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-m", "fixture")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    (src / "job.py").write_text("missing_token = 1")
    for name, body in [("tools/example.py", "tool_name = 1"),
                       ("sudarshana-gateway/src/app.jsx", "function renderApp() {}")]:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text(body)
    page = root / "concepts/test.md"
    with page.open("a", encoding="utf-8") as f:
        f.write("`another_name` `tool_name` `renderApp()` `edit_file`\n"
                "`/about.html` `assets/*.js` `posts/<slug>.md` `python /data/tools/example.py`\n"
                "`tools/gone.py` `https://example.org/guide.md`")
    assert knowledge.refresh_references() == 1
    lint = (root / "lint.md").read_text(encoding="utf-8")
    assert "3 findings" in lint
    assert "missing path logs/missing.md" in lint
    assert "missing path tools/gone.py" in lint
    assert "missing identifier missing_token" in lint
    assert "orphan" in lint
    assert "missing_token" not in (root / "index.md").read_text(encoding="utf-8")


def test_unreadable_checkout_reports_incomplete_and_can_retry(root, monkeypatch):
    assert knowledge.refresh_references() == 2
    assert "References — incomplete" in (root / "lint.md").read_text(encoding="utf-8")
    monkeypatch.setattr(freshness, "check_references", lambda pages, data: [])
    assert knowledge.refresh_references(force=True) == 0
    assert "No missing references." in (root / "lint.md").read_text(encoding="utf-8")


def test_edits_recheck_both_sections_without_consuming_daily_scan(root, monkeypatch):
    class Clock(datetime):
        hour = 7

        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, 26, cls.hour, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(knowledge, "datetime", Clock)
    monkeypatch.setattr(knowledge, "OWNER_TIMEZONE", "America/Los_Angeles")
    calls = []

    def scan(pages, data):
        calls.append(pages[0]["title"])
        return ["missing path logs/missing.md"] if "missing.md" in pages[0]["evidence"] else []

    monkeypatch.setattr(freshness, "check_references", scan)
    knowledge._maintain_knowledge()
    assert calls == ["Test claim"]
    knowledge._maintain_knowledge()
    assert len(calls) == 1
    knowledge.refresh_references()
    assert len(calls) == 2
    assert "missing path logs/missing.md" in (root / "lint.md").read_text(encoding="utf-8")
    page = root / "concepts/test.md"
    page.write_text("# New title", encoding="utf-8")
    import os
    stamp = (root / "index.md").stat().st_mtime_ns + 1_000_000
    os.utime(page, ns=(stamp, stamp))
    knowledge._maintain_knowledge()
    knowledge.refresh_references()
    assert calls == ["Test claim", "Test claim", "New title"]
    report = (root / "lint.md").read_text(encoding="utf-8")
    assert "Last scheduled check: 2026-12-25" in report
    assert "No missing references." in report and "missing path logs/missing.md" not in report
    assert "no 'Evidence:'" in report
    Clock.hour = 8
    knowledge._maintain_knowledge(force=True)
    knowledge.refresh_references()
    assert len(calls) == 5
    assert "Last scheduled check: 2026-12-26" in (root / "lint.md").read_text(encoding="utf-8")


def test_removing_last_page_clears_index(root):
    knowledge._maintain_knowledge()
    (root / "concepts/test.md").unlink()
    knowledge._maintain_knowledge()
    assert "Test claim" not in (root / "index.md").read_text(encoding="utf-8")
