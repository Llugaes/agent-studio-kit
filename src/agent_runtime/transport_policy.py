"""Bound only the wire projection. The archive and SDK history stay intact."""
import json
from dataclasses import dataclass, replace

from agent_runtime.history_budget import compact, estimate
from agent_runtime.providers import ContextOverflow, MissingEvidence, Problem
from . import tracing


@dataclass
class Window:
    question: int
    turns: list[tuple[int, int]]
    skills: set[str]
    packed: int | None = None
    protected: frozenset[int] = frozenset()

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
        # Only known blocks and complete pairs slide. Never infer provenance from JSON.
        for offset, message in enumerate(view.prefix):
            if offset in view.summary_positions:
                turns.append((start + offset, start + offset + 1))
            elif message.kind == "response":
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


def reuse_results(messages, window, rounds, reused):
    """Move the authorized wire value to its last use. Keep SDK history and each pair intact."""
    sources = tool_sources(messages, window.skills)
    batches = sorted({batch for batch, _ in sources.values() if batch > window.question})
    if len(batches) != len(rounds):
        raise MissingEvidence("无法定位本轮复用的工具回执。")
    numbers = dict(zip(batches, rounds))
    positions = {(numbers[batch], messages[i]["tool_call_id"]): i
                 for i, (batch, _) in sources.items() if batch in numbers}
    protected = set()
    for source, target in reused.items():
        if source not in positions or target not in positions:
            raise MissingEvidence("无法定位本轮复用的工具回执。")
        first, last = positions[source], positions[target]
        messages[last] = {**messages[last], "content": messages[first]["content"]}
        messages[first] = {**messages[first], "content": "相同查询的回执已移至后一次调用。"}
        protected.add(last)
    window.protected = frozenset(protected)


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
        if skill or i in window.protected or batch >= max(window.question, latest):
            continue
        if estimate(messages[i].get("content")) < 96:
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
            window.protected = frozenset(i - removed for i in window.protected)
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
        if latest > window.question + removed:
            raise MissingEvidence("当前窗口无法保留本轮工具依据，请缩小范围。")
        raise Problem("本轮输入仍超过宿主配置的窗口，请缩小范围。")
    if retry and not changed:
        raise ContextOverflow("当前问题、规则或最新结果过大，没有可安全精简的内容。")
    return changed


def fit_attempt(body, budget, projections, window, retry, *, previous_size=None):
    """Rebuild both passes on overflow, including when replaying a saved decision."""
    before = estimate(body)
    changed = 0
    for compacting in ((False, True) if retry else (False,)):
        if compacting and previous_size and estimate(body) < previous_size:
            # Removing the tools for a final answer may itself make the request smaller.
            return dict(before=before, after=estimate(body), pruned=changed, retried=True, reduced=True)
        with tracing.step("fit", retry=compacting, limit=budget) as trace:
            trace.capture(before=body["messages"])
            try:
                count = fit(body, budget, retry=compacting, projections=projections, window=window)
                changed += count
                trace.meta.update(pruned=count, tokens=estimate(body) if changed else before)
            finally:
                trace.capture(after=body["messages"])
    return dict(before=before, after=estimate(body) if changed else before,
                pruned=changed, retried=retry)


async def model_step(body, send, budget=None, projections=None, window=None):
    """Fit an already assembled request and allow one compact retry."""
    report = fit_attempt(body, budget, projections, window, False)
    try:
        return await send(), report
    except ContextOverflow:
        count = fit(body, budget, retry=True, projections=projections, window=window)
        report.update(pruned=report["pruned"] + count, after=estimate(body), retried=True)
        return await send(), report


async def prepared_step(send, prepare):
    """Let the provider rebuild a decision at each actual send, including transport retries."""
    overflow = False
    prepared = {}

    def before_send(attempt):
        signature, report = prepare(attempt, overflow)
        prepared.update(signature=signature, budget=report)

    async def request():
        response = await send(before_send)
        return response, prepared["budget"], prepared["signature"]

    try:
        return await request()
    except ContextOverflow:
        overflow = True
        return await request()
