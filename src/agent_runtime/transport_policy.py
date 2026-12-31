"""Bound only the wire projection. The archive and SDK history stay intact."""
import json
from dataclasses import dataclass, replace

from agent_runtime.history_budget import compact, estimate
from agent_runtime.providers import ContextOverflow, Problem
from . import tracing


@dataclass
class Window:
    question: int
    turns: list[tuple[int, int]]
    skills: set[str]
    packed: int | None = None

    def copy(self):
        return replace(self, turns=self.turns.copy())

    @classmethod
    def from_history(cls, messages, view):
        users = [i for i, message in enumerate(messages) if message["role"] == "user"]
        question = users[-1] if users else 0
        start = next((i for i, message in enumerate(messages)
                      if message["role"] not in ("system", "developer")), question)
        start += int(bool(view.shelf))
        turns = []
        # Only recognized pairs can slide. Opaque host notes and explicit references stay.
        for offset, message in enumerate(view.prefix):
            if message.kind == "response":
                i = start + offset
                if i < question and messages[i]["role"] == "assistant" and messages[i-1]["role"] == "user":
                    turns.append((i-1, i+1))
        start += len(view.prefix)
        older = [i for i in users if start <= i < question]
        batches = view.initial_history
        if len(older) == len(batches) and all(
            sum(part["part_kind"] == "user-prompt" for msg in batch for part in msg["parts"]) == 1
            for batch in batches
        ):
            for left, right in zip(older, [*older[1:], question]):
                if all(m["role"] not in ("system", "developer") for m in messages[left:right]):
                    turns.append((left, right))
        packed = start - 1 if view.packed and view.prefix else None
        return cls(question, turns, view.skill_names, packed)


def tool_sources(messages, skills):
    """Resolve IDs within each assistant batch. Providers may recycle them later."""
    sources = {}
    calls = {}
    batch = -1
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            calls = {call.get("id"): call["function"]["name"]
                     for call in message.get("tool_calls") or []}
            batch = i
        elif message["role"] == "tool" and message.get("tool_call_id") in calls:
            sources[i] = (batch, calls[message["tool_call_id"]] in skills)
    return sources


def fit(body, budget, *, retry=False, projections=None, window=None):
    messages = body["messages"]
    if not retry and (not budget or estimate(body) <= budget):
        return 0
    if window is None:
        question = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
        window = Window(question, [], set())
    sources = tool_sources(messages, window.skills)
    latest = max((batch for batch, skill in sources.values() if not skill), default=-1)
    changed = 0

    def enough():
        return not retry and estimate(body) <= budget

    for i, (batch, skill) in sources.items():
        if skill or batch >= max(window.question, latest) or estimate(messages[i].get("content")) < 96:
            continue
        messages[i] = {**messages[i], "content": "[旧工具正文已从工作上下文移除。不要据此推断结果。]"}
        changed += 1
        if enough():
            return changed

    # Only the managed, unmodified packed layout can be projected this way.
    if window.packed is not None:
        index = window.packed
        content = messages[index]["content"]
        payload, end = json.JSONDecoder().raw_decode(content)
        rows = payload["history"]
        left, right = (len(rows) if retry else 1), len(rows)
        while left < right:
            cut = (left + right) // 2
            text = compact({**payload, "history": rows[cut:]}) + content[end:]
            messages[index] = {**messages[index], "content": text}
            if enough():
                right = cut
            else:
                left = cut + 1
        text = compact({**payload, "history": rows[right:]}) + content[end:]
        messages[index] = {**messages[index], "content": text}
        changed += right
        if enough():
            return changed

    # Remove whole turns, including their calls and results, never individual pairs.
    removed = 0
    while window.turns:
        left, right = window.turns.pop(0)
        del messages[left - removed:right - removed]
        removed += right - left
        window.question -= right - left
        changed += 1
        if enough():
            window.turns = [(a-removed, b-removed) for a, b in window.turns]
            return changed

    # Only pre-authorized, structured previews of the most recent batch qualify.
    if projections:
        for index, (batch, skill) in sources.items():
            if skill or batch != latest or batch - removed <= window.question:
                continue
            i = index - removed
            message = messages[i]
            key = message.get("tool_call_id")
            if key not in projections:
                continue
            content = projections[key]()
            if content is None or estimate(content) >= estimate(message.get("content")):
                continue
            messages[i] = {**message, "content": content}
            changed += 1
            if enough():
                return changed
    if budget and estimate(body) > budget:
        raise Problem("本轮输入仍超过宿主配置的窗口，请缩小范围。")
    if retry and not changed:
        raise ContextOverflow("当前问题、规则或最新结果过大，没有可安全精简的内容。")
    return changed


async def model_step(body, send, budget=None, projections=None, window=None):
    before = estimate(body)
    retried = False
    changed = 0
    while True:
        retry = retried
        with tracing.step("fit", retry=retry, limit=budget) as trace:
            trace.capture(before=body["messages"])
            try:
                count = fit(body, budget, retry=retry, projections=projections, window=window)
                changed += count
                trace.meta.update(pruned=count, tokens=estimate(body) if count else before)
            finally:
                trace.capture(after=body["messages"])
        try:
            response = await send()
            break
        except ContextOverflow:
            if retry:
                raise
            retried = True
    return response, dict(before=before, after=estimate(body) if changed else before,
                          pruned=changed, retried=retried)
