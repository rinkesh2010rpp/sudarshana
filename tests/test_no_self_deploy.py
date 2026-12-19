"""The agent can't deploy the app, and no deploy goes out without a .env.

On 2026-12-05 and 2026-12-18 the agent ran `modal deploy` from its own shell.
Its checkout has no .env, so the app went live with empty secrets and every
turn crashed until it was redeployed.
"""
import importlib
import sys

import dotenv
import modal
import pytest

from sudarshana.safety.tool_screen import shell_env

APP = "sudarshana.infra.runtime.modal.app"


def _load_app():
    sys.modules.pop(APP, None)
    return importlib.import_module(APP)


@pytest.fixture(autouse=True)
def _forget_app():
    yield
    sys.modules.pop(APP, None)


def test_shell_gets_no_modal_access_and_no_secrets():
    env = shell_env({
        "MODAL_IS_REMOTE": "1", "MODAL_IDENTITY_TOKEN": "t", "MODAL_SERVER_URL": "u",
        "TELEGRAM_BOT_TOKEN": "s", "GITHUB_TOKEN": "g", "PATH": "/bin", "HOME": "/root",
    })
    assert env == {"GITHUB_TOKEN": "g", "PATH": "/bin", "HOME": "/root"}


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"])
def test_deploy_without_env_values_is_refused(monkeypatch, tmp_path, content):
    path = ""
    if content is not None:
        (tmp_path / ".env").write_text(content)
        path = str(tmp_path / ".env")
    # Patched, so a .env in a folder above tmp_path can't change the result.
    monkeypatch.setattr(dotenv, "find_dotenv", lambda *a, **k: path)
    with pytest.raises(RuntimeError, match="No .env"):
        _load_app()


def test_deploy_with_env_values_loads(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("LLM_BASE_URL=x\n")
    monkeypatch.chdir(tmp_path)
    assert _load_app().app.name == "sudarshana"


def test_running_container_needs_no_env_file(monkeypatch):
    monkeypatch.setattr(dotenv, "find_dotenv", lambda *a, **k: "")
    monkeypatch.setattr(modal, "is_local", lambda: False)
    assert _load_app().app.name == "sudarshana"
