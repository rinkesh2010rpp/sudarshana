"""Exercise the real DeepAgents compaction path without calling an LLM."""
import pytest
from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from sudarshana.core.context import ContextSummarizationMiddleware


def snapshot(label):
    return SystemMessage(f"[Dynamic Context]\n{label}\n\n[Current State]\nstate {label}")


@pytest.mark.parametrize("cutoff", [2, 8])
def test_compaction_and_replay(monkeypatch, cutoff):
    model = FakeListChatModel(responses=["ok"])
    middleware = ContextSummarizationMiddleware(model, backend=None, keep=("messages", 2))
    assert middleware.name == "SummarizationMiddleware"
    summary_inputs = []
    prompts = []
    monkeypatch.setattr(middleware, "_should_summarize", lambda *args: True)
    monkeypatch.setattr(middleware, "_determine_cutoff_index", lambda messages: cutoff)
    monkeypatch.setattr(middleware, "_offload_to_backend", lambda *args: "/history")
    monkeypatch.setattr(middleware, "_create_summary",
                        lambda messages: summary_inputs.append(messages) or "summary")

    def handler(request):
        prompts.append(request.messages)
        return ModelResponse(result=[AIMessage("ok")])

    user = HumanMessage("[Dynamic Context]\nactual user text")
    active = snapshot("active")
    raw = [SystemMessage("Current time: old"), HumanMessage("first"), AIMessage("reply"),
           SystemMessage("(Open asks to Owner: the list could not be read this turn.)"),
           snapshot("old"), user, active, HumanMessage("latest request"),
           AIMessage("", tool_calls=[dict(name="test", args={}, id="t")]),
           ToolMessage("result", tool_call_id="t")]
    state = {"messages": raw}

    def compact():
        for i, message in enumerate(raw):
            message.id = str(i)
        request = ModelRequest(model=model, messages=raw, state=state)
        result = middleware.wrap_model_call(request, handler)
        state.update(result.command.update)
        assert middleware._get_effective_messages(request) == prompts[-1]
        assert not any(isinstance(m, SystemMessage) for m in summary_inputs[-1])

    compact()
    assert [m for m in prompts[-1] if isinstance(m, SystemMessage)] == [active]
    assert user in summary_inputs[-1] + prompts[-1]
    assert prompts[-1][-2:] == raw[-2:]
    previous = prompts[-1]
    newest = snapshot("newest")
    raw.extend([AIMessage("done"), newest, HumanMessage("next question")])
    event = state[SUMMARIZATION_EVENT_KEY]
    assert middleware._apply_event_to_messages(raw, event) == previous + raw[-3:]
    cutoff = len(previous) + 1
    compact()
    assert prompts[-1][1:] == [newest, raw[-1]]
    assert summary_inputs[-1][-1].content == "done"
