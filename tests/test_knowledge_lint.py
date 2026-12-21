"""Knowledge lint: the change-history check must fire on notes, not on words.

Two shapes decide it, both reported 12-15 19:35:

- an edit marker matches as a whole word, so "UNCORRECTED" and
  "EXTENDED_THINKING" are prose, not notes about the page's past;
- a "fixed/changed + date" note is a *date* ("12-15", "2026-12-15"), never a
  count ("fixed 3-5 times", "changed 2-3 files").

The parser is fed real files in tmp_path, so the check is measured where it
runs. The last test drives `_maintain_knowledge` over a temp knowledge dir and
reads the lint.md it writes — the issue text and the printed count, not the
constant.
"""
import textwrap

import pytest

from sudarshana.memory import knowledge


def _page(tmp_path, body, name="probe.md"):
    path = tmp_path / name
    path.write_text(
        textwrap.dedent(
            """\
            # A page

            {body}

            Evidence: written by a test at 12-15 19:35.
            Related: a-check-that-fires-on-correct-prose-leaves-the-library-short
            Added: 2026-12-15 · Updated: 2026-12-15
            """
        ).format(body=textwrap.dedent(body).strip()),
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.parametrize(
    "line",
    [
        "The page is UNCORRECTED in one place and the reason is EXTENDED_THINKING.",
        "Spelling: unCorrected, Extended or superseded by nothing at all.",
    ],
)
def test_a_marker_inside_a_word_is_not_a_note(tmp_path, line):
    assert knowledge._parse_knowledge_page(_page(tmp_path, line))["history"] == []


@pytest.mark.parametrize(
    "line,found",
    [
        ("★ CORRECTED: the limit moved.", "★"),
        ("CORRECTED: the limit moved.", "CORRECTED"),
        ("SUPERSEDED by a newer page on the same question.", "SUPERSEDED"),
    ],
)
def test_a_marker_as_a_word_is_a_note(tmp_path, line, found):
    assert found in knowledge._parse_knowledge_page(_page(tmp_path, line))["history"]


@pytest.mark.parametrize(
    "note,found",
    [
        ("fixed 12-15: the keeper softened the invite.", "fixed 12-15"),
        ("corrected 2026-12-15 — the count was wrong.", "corrected 2026-12-15"),
        ("changed 1-15: the cap is read from the code.", "changed 1-15"),
        ("fixed 12-08: the keeper softened the invite.", "fixed 12-08"),
    ],
)
def test_a_dated_note_is_history(tmp_path, note, found):
    assert found in knowledge._parse_knowledge_page(_page(tmp_path, note))["history"]


@pytest.mark.parametrize(
    "count",
    [
        "fixed 3-5 times before the third attempt.",
        "changed 2-3 files to get the build green.",
        "fixed 12-45 — that is not a date at all.",
        "changed 12-08 files with no colon after it.",
    ],
)
def test_a_count_is_not_a_date(tmp_path, count):
    assert knowledge._parse_knowledge_page(_page(tmp_path, count))["history"] == []


def test_maintain_reports_the_note_and_stays_silent_on_the_count(tmp_path, monkeypatch, capsys):
    root = tmp_path / "knowledge"
    (root / "concepts").mkdir(parents=True)
    (root / "concepts" / "noted.md").write_text(
        _page_body("CORRECTED: the limit moved.", "noted"), encoding="utf-8"
    )
    (root / "concepts" / "counted.md").write_text(
        _page_body("fixed 3-5 times and changed 2-3 files.", "counted"), encoding="utf-8"
    )
    monkeypatch.setattr(knowledge, "KNOWLEDGE_DIR", str(root))

    knowledge._maintain_knowledge(force=True)

    out = capsys.readouterr().out
    assert "maintenance failed" not in out, out
    assert "lint: 1 issue(s)" in out, out  # the note in noted.md, and nothing for the counts
    lint = (root / "lint.md").read_text(encoding="utf-8")
    assert "noted.md: change history in body ('CORRECTED')" in lint
    assert "counted.md: change history" not in lint


def _page_body(paragraph, stem):
    """A schema-clean page except for the paragraph under test.

    The inbound link exists so that the only issue left is the one the test is
    about: each page names the other in Related.
    """
    other = "counted" if stem == "noted" else "noted"
    return textwrap.dedent(
        f"""\
        # The {stem} page

        {paragraph}

        Evidence: written by a test at 12-15 19:35.
        Related: {other}
        Added: 2026-12-15 · Updated: 2026-12-15
        """
    )


def test_a_decision_page_leads_the_index_until_it_is_superseded(tmp_path, monkeypatch):
    """A page in a folder the code doesn't know is left out of the index with
    no warning, so the folder schema.md names has to be one the code reads."""
    root = tmp_path / "knowledge"
    for folder in ("concepts", "decisions"):
        (root / folder).mkdir(parents=True)

    def write(rel, title, extra=""):
        (root / rel).write_text(
            f"# {title}\n\nBody.\n\nEvidence: decisions.md (2026-12-05)\n"
            f"Added: 2026-12-05 · Updated: 2026-12-05\n{extra}",
            encoding="utf-8",
        )

    monkeypatch.setattr(knowledge, "KNOWLEDGE_DIR", str(root))
    write("concepts/a-pattern.md", "A pattern")
    write("decisions/no-deploy.md", "Never deploy the core")
    knowledge._maintain_knowledge(force=True)
    index = (root / "index.md").read_text(encoding="utf-8")
    assert "- decisions/no-deploy.md — Never deploy the core" in index
    assert index.index("## decisions") < index.index("## concepts")

    write("decisions/deploy-on-ask.md", "Deploy the core only when asked")
    write("decisions/no-deploy.md", "Never deploy the core", "Superseded-by: deploy-on-ask (2026-12-20)\n")
    knowledge._maintain_knowledge(force=True)
    live, history = (root / "index.md").read_text(encoding="utf-8").split("## superseded")
    assert "decisions/deploy-on-ask.md" in live
    assert "decisions/no-deploy.md" not in live
    assert "decisions/no-deploy.md → deploy-on-ask" in history
