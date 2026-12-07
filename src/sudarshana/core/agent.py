"""Building the agent and running one turn."""
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from sudarshana.core.config import OWNER_NAME, VOLUME_PATH
from sudarshana.core.messages import _final_message, _format_blurb, _timestamp
from sudarshana.core.models import build_models
from sudarshana.core.prompt import render_system_prompt
from sudarshana.core.tracing import _build_call_logger, _build_timing_handler
from sudarshana.integrations.a2a import _a2a_log, _a2a_screen
from sudarshana.integrations.broker import broker_register, broker_request
from sudarshana.memory.asks import ASK_DEFAULT_DAYS, _ask_create, _ask_resolve, _asks_context
from sudarshana.memory.inbox import _inbox_intake_context, _inbox_set_status
from sudarshana.memory.knowledge import _maintain_knowledge
from sudarshana.memory.report import _report_save
from sudarshana.memory.roadmap import (
    _initiative_create,
    _initiative_update,
    _roadmap_context,
    _roadmap_view,
    _task_add,
    _task_update,
)
from sudarshana.safety.tool_screen import (
    SHELL_WITHHELD_SECRETS,
    TOOL_SCREEN_ENABLED,
    _build_tool_screen,
)

# --- Conversation thread: LangGraph checkpointer -----------------------------
# Every turn — Telegram message or hourly wake-up — runs on one
# checkpointed thread, so a reply ("yes, do it") sees the conversation before
# it, including the wake-up report it answers. The thread keeps everything —
# tool calls and results too; deepagents' built-in SummarizationMiddleware
# condenses the oldest part when it nears the context limit.
#
# Storage is a SQLite file (SqliteSaver, opened by deps.checkpoints.open()
# in build_agent()). On Modal the live copy is on the container's disk;
# run_turn saves it back to the Volume before each round of tool calls and
# after every turn, crashed or not (infra/storage/sqlite/checkpoints.py says
# why), so a turn killed at the timeout still leaves its work in the thread. Turns run
# one at a time (max_containers=1), so only a redeploy can overlap two turns in two containers; then they race on the file: last commit
# wins, and the other turn's exchange drops out of the thread. Acceptable for
# one user.
CHECKPOINT_DB_PATH = os.path.join(VOLUME_PATH, "checkpoints.db")
CONVERSATION_THREAD = {"configurable": {"thread_id": "sudarshana"}}


# Max graph steps per turn; also quoted in the Telegram message when hit.
# ~4 steps per model call. 200 (~50 calls) was hit by ~1 in 3 turns on
# 11-13..11-14, mostly while writing notes after the work landed; those turns
# were 97% unique tool calls, i.e. real work, not loops. 300 (~75 calls)
# still stops a runaway.
RECURSION_LIMIT = 300
# Returned by _invoke() when a turn hit the step cap instead of finishing, so
# callers can close the turn with an honest outcome rather than "done".
STEP_LIMIT = "step-limit"
# Returned when the turn raised (a model error, a broken checkpoint file...)
# or its thread could not be saved. The reply says what broke.
CRASHED = "crashed"


class Agent:
    """A built agent: the LangGraph graph, plus what its tools reach per turn."""

    def __init__(self, deps):
        self.deps = deps
        self.graph = None
        self.a2a = None
        # The turn report_status writes to. Set per turn, not read from the
        # status store's `current`: inputs in a container run one at a time,
        # while `current` is shared across containers and names whichever turn
        # started last.
        self.turn_key = None


@dataclass
class TurnResult:
    reply: str
    outcome: str  # "done", STEP_LIMIT or CRASHED


def build_agent(deps) -> Agent:
    """Build the agent once per container; every turn reuses it."""
    agent = Agent(deps)
    from deepagents import create_deep_agent
    from deepagents.backends import CompositeBackend, LocalShellBackend
    from deepagents.backends.filesystem import FilesystemBackend
    from deepagents.middleware.memory import MemoryMiddleware
    from deepagents.middleware.skills import SkillsMiddleware
    from deepagents.middleware.summarization import SummarizationMiddleware
    from langchain_core.tools import tool

    # Appends state.md and the knowledge index to the compiled system
    # message. The small custom template keeps per-call cost low (the
    # default MEMORY_SYSTEM_PROMPT is ~1.6k tokens, geared to AGENTS.md).
    #
    # Stock MemoryMiddleware loads once per thread, which on the
    # checkpointed thread would pin the first state.md forever, so reload
    # every turn. Upstream bug: langchain-ai/deepagents#6122 — drop this
    # subclass once a release fixes it.
    class FreshMemoryMiddleware(MemoryMiddleware):
        def before_agent(self, state, runtime, config):
            state = {k: v for k, v in state.items() if k != "memory_contents"}
            return super().before_agent(state, runtime, config)

    memory_middleware = FreshMemoryMiddleware(
        backend=FilesystemBackend(root_dir="/"),
        sources=[
            f"{VOLUME_PATH}/memory/state.md",
            f"{VOLUME_PATH}/memory/knowledge/index.md",
        ],
        add_cache_control=False,  # Anthropic-only
        system_prompt=(
            "--- where I am right now (from /data/memory/state.md, "
            "refreshed each cycle; the canonical files "
            "roadmap store/docs/VISION/logs always win on disagreement) "
            "---\n{agent_memory}"
        ),
    )

    # Skills library at /data/skills/ (README.md there documents the
    # format). Same load-once-per-thread issue as memory, so rescan every
    # turn. Upstream: langchain-ai/deepagents#5416 — drop once fixed.
    class FreshSkillsMiddleware(SkillsMiddleware):
        def before_agent(self, state, runtime, config):
            state = {k: v for k, v in state.items() if k != "skills_metadata"}
            return super().before_agent(state, runtime, config)

    # Only when a skill actually exists. The middleware's own instructions
    # ("no skills available yet", plus its how-to) ride on every model call
    # and cost ~480 tokens to say the library is empty; /data/skills holds
    # only its README. The scan runs once per container start, so a newly
    # written skill is picked up at the next cold start, not mid-container.
    skills_dir = Path(f"{VOLUME_PATH}/skills")
    has_skills = any(skills_dir.glob("*/SKILL.md"))
    skills_middleware = (
        FreshSkillsMiddleware(
            backend=FilesystemBackend(root_dir="/"),
            sources=[f"{VOLUME_PATH}/skills/"],
        )
        if has_skills
        else None
    )

    @tool
    def search_web(query: str) -> str:
        """Search the public web (DuckDuckGo). Use when you need current
        or external information that isn't in your files: news, docs,
        prices, facts. Free, no API key. Returns a few top results as
        plain text: title, URL, and a short snippet."""
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        try:
            with DDGS() as ddgs:
                raw = ddgs.text(query, max_results=5) or []
        except RatelimitException:
            return "(no results: DuckDuckGo rate-limited this search — try again shortly)"
        except TimeoutException:
            return "(no results: DuckDuckGo search timed out — try again shortly)"
        except DDGSException as e:
            # ddgs raises (not returns []) when a query matches nothing;
            # "search failed" made the agent misread that as throttling.
            if "no results" in str(e).lower():
                return "(no results for this query — try different wording)"
            return f"(search failed: {e})"

        results = []
        for r in raw:
            title = r.get("title", "").strip()
            url = r.get("href", "").strip()
            body = r.get("body", "").strip()
            if title or url:
                results.append(f"- {title}\n  {url}")
                if body:
                    results[-1] += f"\n  {body}"
        return "\n\n".join(results) if results else "(no results)"

    search_tools = [search_web]

    # The model acts on the visitor inbox only through these tools and the
    # per-call intake note, never by editing /data/visitor-inbox.db.

    @tool
    def inbox_review() -> str:
        """Review the visitor-inbox queue: list PRIVATE received items
        awaiting your policy check, plus any already-public board items
        awaiting work. Nothing you type into the form is public until you
        approve it. Returns a compact summary (or that the inbox is idle)."""
        ctx = _inbox_intake_context()
        return (
            ctx
            if ctx
            else f"Visitor inbox idle: 0 pending, 0 active."
        )

    @tool
    def inbox_set_status(item_id: str, status: str, note: str = "", artifact_link: str = "", answer: str = "") -> str:
        """Advance one visitor-inbox item through its lifecycle. The ONLY
        call that makes an item public (approve received -> submitted) or
        retracts one from the public board (-> rejected, private terminal;
        or submitted -> in_progress -> completed to work it). Forward-only,
        validated transitions only. Use only after your own policy judgment.
        When COMPLETING an item (-> completed) write the full answer as its
        OWN long-form content entity via answer=<the detailed response>:
        paragraphs like a blog post but NOT a blog — the item row carries
        only the link to it (artifact_link -> answer id) and the public
        board's detail view serves the full text. artifact_link is optional
        and only for an external artifact. note is the private audit trail
        only.
        Returns a short result string."""
        res = _inbox_set_status(deps, item_id, status, note=note, artifact_link=artifact_link, answer=answer)
        if res.get("ok"):
            vis = "PUBLIC (on the site board)" if res.get("public") else "private"
            return f"ok: {item_id} -> {status} ({vis})"
        return f"failed: {res.get('error', 'unknown')}"

    inbox_tools = [inbox_review, inbox_set_status]

    def _owner_doc(fn):
        """Fill {owner} / {owner_channel} in a tool's docstring (the model
        reads it as the tool's description), from config and this deps."""
        fn.__doc__ = fn.__doc__.replace("{owner_channel}", deps.owner_notifier.channel).replace("{owner}", OWNER_NAME)
        return fn

    @tool
    @_owner_doc
    def ask_owner(question: str, why: str, options: str = "", expires_days: int = ASK_DEFAULT_DAYS) -> str:
        """Ask {owner} for something only they can give — a decision, an
        approval, a merge, an action on their side. Sends them one {owner_channel}
        message right away and tracks it as an open ask until you close it
        with resolve_ask or it lapses (expires_days, default 3, max 14).
        One question per ask, short enough to answer from a phone. why= is
        the one-line reason it's blocked on them; options= lists the choices
        if there are any (put your recommendation first). At most 3 asks
        can be open at once. Returns the ask id, or why it wasn't sent."""
        res = _ask_create(deps, question, why, options=options, expires_days=expires_days)
        if res.get("ok"):
            return f"sent: [{res['id']}], open until {res['expires']}"
        return f"not sent: {res['error']}"

    @tool
    @_owner_doc
    def resolve_ask(ask_id: str, outcome: str, status: str = "answered") -> str:
        """Close an open ask to {owner}. status='answered' when they answered
        it; status='dropped' when you no longer need it (it got done
        another way, the work moved on, it was wrong to ask). outcome= is
        one line: what they said, or why it's no longer needed."""
        res = _ask_resolve(deps, ask_id, outcome, status=status)
        if res.get("ok"):
            return f"closed: [{res['id']}] {res['status']}"
        return f"failed: {res['error']}"

    @tool
    @_owner_doc
    def report_status(doing: str, why: str, worked_on: list[str] | None = None,
                      next_step: str = "") -> str:
        """Tell {owner} where things stand. They read this on /control at
        any time to see what you are doing and why. Call it ONCE, as the
        last thing in EVERY turn — hourly or their message — after the work
        and the log line. Each call replaces the last report.
        doing= one plain sentence: what this turn did, or what is under
        way. why= the reason in terms of what {owner} asked for (quote their
        words when you can), not your internal bookkeeping. worked_on=
        the roadmap items this turn worked on, each "initiative" or
        "initiative/task" (e.g. ["gate-axe/t2", "post-meta"]); [] for a
        turn that wasn't roadmap work (blog, inbox, a chat). Ids are
        checked against the roadmap; progress (status, done_when, tasks
        done/left) is filled in from it, so don't restate it. next_step=
        what the next turn will do, or "waiting on {owner}" when it is
        blocked on an open ask. Plain words; no file paths or commit
        hashes unless they need them to act."""
        res = _report_save(deps, agent.turn_key, doing, why,
                           worked_on=worked_on, next_step=next_step)
        if res.get("ok"):
            return f"reported at {res['report']['reported_at']}"
        return f"not reported: {res['error']}"

    ask_tools = [ask_owner, resolve_ask, report_status]

    # The roadmap: initiatives and their tasks. These tools are the only
    # writers of /data/memory/roadmap.json; the prose lives in each
    # initiative's doc (/data/actions/<id>.md).

    def _rm_fail(res: dict) -> str:
        return f"failed: {res.get('error', 'unknown')}"

    @tool
    def roadmap_view(initiative_id: str = "") -> str:
        """Read the roadmap. With no id: every initiative, one line each
        (status, priority, open tasks). With an id: that
        initiative in full — objective, done_when, doc, every task with
        its handoff and deliverables."""
        return _roadmap_view(initiative_id)

    @tool
    @_owner_doc
    def create_initiative(id: str, title: str, objective: str, done_when: str,
                          asked_by: str = "", status: str = "proposed", priority: int = 0,
                          links: list[str] | None = None) -> str:
        """Add an initiative to the roadmap. id= short lower-kebab-case
        (e.g. "gate-axe"). objective= the outcome in one or two
        sentences; done_when= the finish line, checkable. asked_by=
        {owner}'s words if they asked for it. status= 'proposed' (default)
        or 'active' — an initiative of your own stays proposed until they
        says yes. priority= lower runs first (0 default). links= extra
        /data paths or URLs. Creates the doc /data/actions/<id>.md if it
        doesn't exist; write your notes there. Add its tasks with add_task."""
        res = _initiative_create(deps, id, title, objective, done_when, asked_by=asked_by,
                                 status=status, priority=priority, links=links)
        if not res.get("ok"):
            return _rm_fail(res)
        it = res["initiative"]
        return f"created {it['id']} [{it['status']}], doc {it['doc']}"

    @tool
    def update_initiative(id: str, status: str = "", title: str = "", objective: str = "",
                          done_when: str = "", priority: int | None = None,
                          blocked_on: str = "", reason: str = "", outcome: str = "",
                          links: list[str] | None = None) -> str:
        """Change an initiative. You keep its status current yourself.
        Status moves allowed: proposed -> active | declined; active ->
        waiting (needs blocked_on=, e.g. 'ask 3f2a') | blocked (needs
        reason=) | done | declined; waiting -> active | blocked |
        declined; blocked -> active | declined. done/declined need
        outcome= and are final; the doc moves to /data/actions/archive/.
        links= replaces the list."""
        res = _initiative_update(deps, id, status=status, title=title, objective=objective,
                                 done_when=done_when, priority=priority,
                                 blocked_on=blocked_on, reason=reason,
                                 outcome=outcome, links=links)
        if not res.get("ok"):
            return _rm_fail(res)
        it = res["initiative"]
        return f"ok: {it['id']} [{it['status']}], doc {it['doc']}"

    @tool
    def add_task(initiative_id: str, title: str, done_when: str, position: int | None = None) -> str:
        """Add a task to an initiative: one deliverable that takes about
        1-3 cycles (bigger than that, split it). done_when= what proves it
        finished. position= 1-based place in the queue (default: last).
        Tasks run in queue order, one 'doing' at a time."""
        res = _task_add(deps, initiative_id, title, done_when, position=position)
        if not res.get("ok"):
            return _rm_fail(res)
        return f"added {res['initiative']}/{res['task']['id']}"

    @tool
    def update_task(initiative_id: str, task_id: str, status: str = "", title: str = "",
                    done_when: str = "", handoff: str = "", deliverables: list[str] | None = None,
                    blocked_on: str = "", reason: str = "") -> str:
        """Change a task. Status moves allowed: todo -> doing | dropped;
        doing -> todo | waiting (needs blocked_on=) | blocked (needs
        reason=) | done | dropped; waiting/blocked -> doing | dropped.
        Waiting needs blocked_on= (e.g. 'ask 3f2a'); move it back to
        doing yourself once that's settled. Only
        one task per initiative is 'doing', and only on an active
        initiative. done needs deliverables= (URLs or existing /data paths
        it produced) and a handoff=; dropped needs reason=. handoff= one or
        two lines the NEXT cycle reads first — set it every cycle you work
        the task, even if it's not done. deliverables= are added to the
        list."""
        res = _task_update(deps, initiative_id, task_id, status=status, title=title,
                           done_when=done_when, handoff=handoff, deliverables=deliverables,
                           blocked_on=blocked_on, reason=reason)
        if not res.get("ok"):
            return _rm_fail(res)
        t = res["task"]
        return f"ok: {res['initiative']}/{t['id']} [{t['status']}]"

    roadmap_tools = [roadmap_view, create_initiative, update_initiative, add_task, update_task]
    broker_tools = [tool(broker_register), tool(broker_request)]
    search_tools = [*search_tools, *inbox_tools, *ask_tools, *roadmap_tools, *broker_tools]

    # Which model(s), and the context limits that go with them: see
    # core/models.py. Production is OpenRouter alone, or a self-hosted server
    # (USE_SELF_HOSTED=1) with OpenRouter taking the calls it fails. Groq
    # was tried and dropped: its 8K tokens/min cap is below this agent's
    # ~12K-token calls.
    #
    # deepagents (>=0.7.22) refuses any call above 95% of max_input_tokens
    # minus max_tokens: on OpenRouter 128K → ~88K. DeepSeek V4 takes 1M, but
    # unpinned hosts may cap lower, so stay conservative. Summarization is
    # set explicitly below, not as a fraction of this limit (the default 85%
    # would sit above that budget and never get to run).
    models = build_models()
    llm = models.primary

    # The shell is passed an explicit env = os.environ minus the named
    # secrets (SHELL_WITHHELD_SECRETS: model, Telegram, broker, web chat
    # and the like); the system
    # vars and GITHUB_TOKEN stay. This only raises the bar — it stops a
    # naive `env`/`printenv` dump and accidental logging of those keys. It
    # is NOT isolation: the parent Python process still holds every secret
    # (the model client needs them), so a shell child can read them from
    # /proc/<ppid>/environ, and a secret added to .env later passes through
    # until it is named here. The real fix is running the shell in a
    # separate sandbox without the secrets (not done yet). virtual_mode=
    # False so file tools and the shell agree on paths (the default remaps
    # "/X" to "/data/X" for file tools only). The no-route CompositeBackend
    # only sets artifacts_root:
    # middleware writes compacted history and evicted tool results under
    # <artifacts_root>/, which defaults to "/" (container disk, lost on
    # restart). Everything else passes through to the shell backend.
    shell_env = {
        k: v for k, v in os.environ.items() if k not in SHELL_WITHHELD_SECRETS
    }
    backend = CompositeBackend(
        default=LocalShellBackend(
            root_dir=VOLUME_PATH,
            virtual_mode=False,
            env=shell_env,
            inherit_env=False,
        ),
        routes={},
        artifacts_root=VOLUME_PATH,
    )

    def summarization():
        # Replaces the built-in one by name. Compacts the thread at ~70K
        # tokens on OpenRouter, 60% of the window on a self-hosted server, and
        # keeps the last ~8K.
        return SummarizationMiddleware(
            models.summarizer(),
            backend=backend,
            trigger=("tokens", models.summarize_at),
            keep=("tokens", models.keep),
            # The class default (4000) shows the summary model only the
            # last 4K tokens; the built-in factory passes None (all of it).
            trim_tokens_to_summarize=None,
            truncate_args_settings={
                "trigger": ("tokens", models.summarize_at),
                "keep": ("tokens", models.keep),
            },
        )

    checkpointer = deps.checkpoints.open()

    # deepagents no longer adds write_todos by default; the prompt relies on it.
    from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT
    from langchain.agents.middleware import ModelFallbackMiddleware, TodoListMiddleware

    # A failed call on the main model (server down, timeout, error) is
    # retried on the next one: same request, so the turn carries on.
    fallback = [ModelFallbackMiddleware(*models.fallbacks)] if models.fallbacks else []

    from a2a_hotplug import A2AMiddleware

    # Registers add_agent / send_agent_task / check_agent_task itself (like
    # deepagents' FilesystemMiddleware). Middleware tools aren't handed to
    # the `task` subagent, which keeps outward A2A calls in the main agent.
    # Also the handle for the /agents controls in telegram_turn / chat_turn.
    agent.a2a = A2AMiddleware(
        store=deps.a2a_kv, screen=_a2a_screen, notify=deps.owner_notifier.send, log=_a2a_log
    )

    main_middleware = [
        *fallback,
        memory_middleware,
        *([skills_middleware] if skills_middleware else []),
        TodoListMiddleware(),
        agent.a2a,
        summarization(),
    ]
    # deepagents doesn't hand custom middleware to its auto-added
    # general-purpose subagent, which has search_web and execute too, so
    # declare it with its own. A declared subagent gets the main agent's
    # model and tools but not its middleware.
    subagent_middleware = [*fallback, summarization(), TodoListMiddleware()]
    if TOOL_SCREEN_ENABLED:
        taster = _build_tool_screen()  # one instance, shared by both
        main_middleware.append(taster)
        subagent_middleware.append(taster)

    agent.graph = create_deep_agent(
        model=llm,
        system_prompt=render_system_prompt(deps.owner_notifier.channel),
        middleware=main_middleware,
        subagents=[{**GENERAL_PURPOSE_SUBAGENT, "middleware": subagent_middleware}],
        tools=search_tools,
        checkpointer=checkpointer,
        backend=backend,
    )
    return agent


def run_turn(agent: Agent, message: str, trigger: str, turn_key: str | None = None,
             owner_facing: bool = True) -> TurnResult:
    """Run one turn and return its reply. Sending the reply is the caller's
    job: the interface the message came in on answers on that interface.
    `owner_facing=False` (an A2A turn, whose reply goes to another agent)
    leaves a checkpoint-reset note in the store; the caller hands it to the
    owner itself."""
    from langgraph.errors import GraphRecursionError

    # The turn this call belongs to, for report_status. An attribute on
    # this instance, not current._turn_key: inputs in this container run
    # one at a time, while `current` is shared across containers and
    # names whichever turn started last.
    agent.turn_key = turn_key

    invoke_input = {
        "messages": [
            # Current time goes in a fresh system message per call; baked
            # into the compiled system_prompt it would go stale. Kept as-is
            # until a better mechanism turns up.
            {
                "role": "system",
                "content": f"Current time: {_timestamp()}",
            },
            # Visitor inbox items, every cycle; adds nothing when idle.
            *([] if not (_icc := _inbox_intake_context()) else [
                {"role": "system", "content": f"Visitor inbox intake:\n{_icc}"}
            ]),
            # Open asks to the owner, every turn; adds nothing when none.
            *([] if not (_acx := _asks_context(agent.deps)) else [
                {"role": "system", "content": _acx}
            ]),
            # The roadmap's focus initiative, current task and handoff.
            {"role": "system", "content": _roadmap_context()},
            {"role": "user", "content": message},
        ]
    }
    # The step cap catches a looping run; the timeout is the real backstop.
    cfg = {"callbacks": [_build_timing_handler(), _build_call_logger(trigger)], "recursion_limit": RECURSION_LIMIT, **CONVERSATION_THREAD}
    checkpoints = agent.deps.checkpoints
    # A reset leaves an empty thread, so this turn cannot know it happened:
    # the store says so once, and the reply carries it to the owner.
    reset_note = _take_reset_note(checkpoints) if owner_facing else ""
    try:
        result = _run_and_save_as_it_goes(agent, invoke_input, cfg)
    except GraphRecursionError:
        # Don't let this crash the invocation — that sends nothing back.
        # Report and move on.
        # A distinct outcome, not "done": this turn did not finish, and
        # closing it as "done" hid exactly the failure the panel exists to
        # show. The callers record it as the `step-limit` outcome.
        # The work so far is real, so its thread is kept.
        _save_thread(checkpoints)
        return TurnResult(
            reply=f"[hit the {RECURSION_LIMIT}-step safety limit this cycle without finishing — "
            "stopping. Likely looping or over-scoped. No trace for this run.]"
            + reset_note,
            outcome=STEP_LIMIT,
        )
    except Exception as e:  # noqa: BLE001 — any crash becomes a report, not silence
        # A crash used to raise past the caller: no reply, no storage commit,
        # and nobody told. On 2026-11-30 an OpenRouter 402 did that, the
        # checkpoint file was left half-written, and turns failed silently
        # for two days. Now the thread is saved like any turn's (the work
        # before the crash is real, and the next turn should see it), and the
        # reply says what broke, so the caller sends it like any other.
        traceback.print_exc()
        saved = _save_thread(checkpoints)
        return TurnResult(
            reply=f"[turn crashed: {type(e).__name__}: {str(e)[:300]} — "
            + ("what it did before the crash is kept in the thread"
               if saved else "the thread could not be saved; the next turn starts from the one before")
            + "; files it wrote are kept. Traceback in the logs.]"
            + reset_note,
            outcome=CRASHED,
        )
    finally:
        # Rebuild index.md / lint.md if the turn changed any knowledge
        # page — before the caller's storage commit, so they land with it.
        _maintain_knowledge()
    # Full trace of this turn to the modal logs for debugging (the thread
    # holds every earlier turn too, so start at this turn's message); only
    # the agent's final message is the reply.
    msgs = result.get("messages", [])
    start = max(
        (i for i, m in enumerate(msgs) if type(m).__name__ == "HumanMessage" and m.content == message),
        default=0,
    )
    print(_format_blurb(msgs[start:]))
    reply = _final_message(msgs)
    if not _save_thread(checkpoints):
        return TurnResult(
            reply=reply + "\n\n[the conversation thread could not be saved this turn — "
            "the next turn starts from the one before. Traceback in the logs.]"
            + reset_note,
            outcome=CRASHED,
        )
    return TurnResult(reply=reply + reset_note, outcome="done")


def _take_reset_note(checkpoints) -> str:
    """The reply suffix for a checkpoint reset: "" when there was none.

    Bracket-wrapped and taken exactly once — the store clears it, so only
    the first reply after a reset mentions it. A store without the method
    (tests, or a different implementation) simply has nothing to say.
    """
    take = getattr(checkpoints, "take_reset_note", None)
    if take is None:
        return ""
    note = take()
    return f"\n\n[{note}]" if note else ""


def _run_and_save_as_it_goes(agent: Agent, invoke_input, cfg) -> dict:
    """Run the graph, saving the thread to storage each time tools are about
    to run. Returns the final state, like graph.invoke.

    A turn that Modal kills at its timeout runs no except or finally: the
    container goes, and its local copy of the thread with it. Until
    2026-12-06 the thread was saved only at turn end, so four killed turns
    in a row (16:00-18:25 PST) each started from the same 175 messages,
    reran the same 25-minute gate and were killed again, with no reply.

    A tool is where a turn waits longest, so the thread is saved just
    before one runs: a killed turn then keeps everything up to the call
    that never returned, and the next turn knows it was made.
    "sync" durability writes each step's checkpoint before the next step
    starts, so the copy saved here is complete; the trim in save() keeps
    the file small.
    """
    storage = getattr(agent.deps, "storage", None)
    result, saved_for = None, None
    for state in agent.graph.stream(invoke_input, config=cfg, stream_mode="values", durability="sync"):
        result = state
        msgs = state.get("messages") or []
        last = msgs[-1] if msgs else None
        key = getattr(last, "id", None) or id(last)
        if last is None or not getattr(last, "tool_calls", None) or key == saved_for:
            continue
        saved_for = key
        start = time.monotonic()
        if _save_thread(agent.deps.checkpoints) and storage is not None:
            try:
                storage.commit()
            except Exception:  # noqa: BLE001 — a failed save must not end the turn
                traceback.print_exc()
        print(f"[timing] thread saved in {time.monotonic() - start:.1f}s")
    return result


def _save_thread(checkpoints) -> bool:
    """Save the turn's thread before the caller's storage commit. False if
    it failed; the last good save on the Volume is untouched either way."""
    try:
        checkpoints.save()
        return True
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return False
