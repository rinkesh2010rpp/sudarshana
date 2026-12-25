"""Keep per-turn context out of summaries and compacted conversation history."""
from deepagents.middleware.summarization import SummarizationMiddleware, _resolve_cutoff_index
from langchain_core.messages import SystemMessage


def _snapshot(message):
    # Match only application system messages, including the two older checkpoint
    # formats. User text and tool output can contain identical headings.
    return (isinstance(message, SystemMessage) and isinstance(message.content, str)
            and message.content.startswith((
                "[Dynamic Context]\n", "Current status\nCurrent time:", "Current time:",
                "Visitor inbox intake:", "Open asks to ", "(Open asks to ",
                "Asks that lapsed with no answer",
                "Roadmap:", "Roadmap (from the roadmap store", "(Roadmap:",
            )))


def _retained_indices(messages, event):
    """Map the compacted tail back to the checkpoint, excluding the summary."""
    cutoff = _resolve_cutoff_index(messages, event)
    end = event.get("created_at_index")
    if not isinstance(end, int):
        return list(range(cutoff, len(messages)))
    end = min(len(messages), end + cutoff - event["cutoff_index"])
    # Freeze cleanup at compaction time. Later turns append normally until
    # the next compaction, so an arriving turn never changes the cached tail.
    latest = next((i for i in reversed(range(end)) if _snapshot(messages[i])), None)
    indices = [i for i in range(cutoff, end) if not _snapshot(messages[i]) or i == latest]
    # A long tool loop can push even the active snapshot past the cutoff.
    if latest is not None and latest < cutoff:
        indices.insert(0, latest)
    indices.extend(range(max(end, cutoff), len(messages)))
    return indices


class ContextSummarizationMiddleware(SummarizationMiddleware):
    # DeepAgents replaces its default middleware by this exact name.
    name = "SummarizationMiddleware"

    def _partition_messages(self, conversation_messages, cutoff_index):
        older, tail = super()._partition_messages(conversation_messages, cutoff_index)
        latest = next((m for m in reversed(conversation_messages) if _snapshot(m)), None)
        older = [m for m in older if not _snapshot(m)]
        tail = [m for m in tail if not _snapshot(m) or m is latest]
        if latest is not None and not any(m is latest for m in tail):
            tail.insert(0, latest)
        return older, tail

    @staticmethod
    def _apply_event_to_messages(messages, event):
        effective = SummarizationMiddleware._apply_event_to_messages(messages, event)
        if not event or "summary_message" not in event or "cutoff_index" not in event:
            return effective
        cutoff = _resolve_cutoff_index(messages, event)
        # Use DeepAgents' processed copies (e.g. stripped reasoning) for the tail.
        return [effective[0], *(messages[i] if i < cutoff else effective[1 + i - cutoff]
                                for i in _retained_indices(messages, event))]

    @staticmethod
    def _compute_state_cutoff(event, effective_cutoff, messages=None):
        # The parent assumes a contiguous tail. Skipped snapshots mean the next
        # summary's cutoff must instead be mapped back to the original thread.
        if not event or messages is None or not effective_cutoff:
            return SummarizationMiddleware._compute_state_cutoff(event, effective_cutoff, messages)
        indices = _retained_indices(messages, event)
        if effective_cutoff > len(indices):
            return len(messages)
        # A snapshot carried forward from before the cutoff must never
        # rewind the thread and bring back already summarized messages.
        return max(_resolve_cutoff_index(messages, event), indices[effective_cutoff - 1])
