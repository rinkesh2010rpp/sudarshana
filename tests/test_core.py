"""The small core pieces PR 3 added: the dedup helper and the owner-channel prompt.

Why: Telegram's dedup now goes through one helper any channel can use, and
the prompt names the owner's chat from the notifier instead of hard-coding
"Telegram". These pin that the helper keeps a bounded window per scope, and
that the prompt has exactly the two channel slots it had Telegram mentions.
"""
from sudarshana.core import dedup, prompt
from sudarshana.infra.storage.local.stores import DictKV


def test_seen_is_per_scope_and_bounded():
    kv = DictKV()
    assert not dedup.is_seen(kv, "seen:webhook", 1)
    dedup.mark_seen(kv, "seen:webhook", 1, window=3)
    assert dedup.is_seen(kv, "seen:webhook", 1)
    assert not dedup.is_seen(kv, "seen:run", 1)
    for i in range(2, 6):
        dedup.mark_seen(kv, "seen:webhook", i, window=3)
    assert kv.get("seen:webhook") == [3, 4, 5]


def test_marking_twice_keeps_one_copy_at_the_end():
    kv = DictKV()
    for i in (1, 2, 1):
        dedup.mark_seen(kv, "s", i, window=10)
    assert kv.get("s") == [2, 1]


def test_prompt_names_the_owner_channel_twice():
    assert prompt.SYSTEM_PROMPT.count("{owner_channel}") == 2
    rendered = prompt.render_system_prompt("Telegram")
    assert "They get it on Telegram as" in rendered
    assert f"a Telegram webhook (this chat, private to {prompt.OWNER_NAME})" in rendered


def test_rendered_prompt_has_no_placeholders_left():
    rendered = prompt.render_system_prompt("Telegram")
    for name in ("owner_channel", "owner", "schema_path", "source_repo", "site_repo", "site_repo_name"):
        assert "{" + name + "}" not in rendered
    assert f"github.com/{prompt.SOURCE_REPO} — your own source" in rendered


def test_prompt_points_at_the_schema_that_shipped_with_the_code():
    """Not the agent's /data checkout, which can be behind the running code."""
    from pathlib import Path

    from sudarshana.memory import knowledge

    shipped = Path(knowledge.__file__).resolve().parents[1] / "schema.md"
    assert Path(prompt.SCHEMA_PATH) == shipped and shipped.is_file()
    rendered = prompt.render_system_prompt("Telegram")
    assert prompt.SCHEMA_PATH in rendered
    assert "src/sudarshana/memory/schema.md" not in rendered.replace(prompt.SCHEMA_PATH, "")


def test_tool_constitution_names_the_owner():
    from sudarshana.safety import tool_screen

    assert "{OWNER_NAME}" not in tool_screen.TOOL_CONSTITUTION
    assert f"personal details about {tool_screen.OWNER_NAME}." in tool_screen.TOOL_CONSTITUTION
