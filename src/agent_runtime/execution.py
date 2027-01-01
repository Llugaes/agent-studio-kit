"""A turn owns its clocks and counters. Nested transports share the same remaining time."""

import asyncio
import time
from contextvars import ContextVar

import httpx

from .providers import Problem
from .registry import notify

current = ContextVar("runtime_execution", default=None)
HELPERS = frozenset(
    ("read_fields", "read_receipt", "context_edit", "discover_mcp", "load_groups")
)


class Deadline(Problem):
    def __init__(self, phase):
        self.phase = phase
        super().__init__(phase + "_timeout")


class Execution:
    def __init__(self, definition):
        self.options = definition.options
        from .checkpoints import active

        self.journal = active.get()
        spent = self.journal.run.get("elapsedActive", 0) if self.journal else 0
        self.deadline = time.monotonic() + self.options.turn_timeout_s - spent
        self.max_calls = definition.maxCalls
        self.max_tools = definition.maxTools
        self.attempts = 0
        self.used = {"business": 0, "helper": 0}
        self.skills = {a.op for a in definition.abilities if a.kind == "skill" and not a.pinned}
        if self.skills:
            self.used["skill"] = 0
        self.events = []
        self.semaphores = {
            op: asyncio.Semaphore(limit.parallelism)
            for op, limit in self.options.tools.by_name.items()
            if limit.parallelism
        }

    def record(self, phase, **fields):
        self.events.append(dict(phase=phase, **fields))
        notify("runtime_budget", phase=phase, **fields)

    def category(self, op):
        if op in self.skills:
            return "skill"
        return "helper" if op in HELPERS else "business"

    def allowed(self, op, seen):
        category = self.category(op)
        tools = self.options.tools
        quota = getattr(tools, category + "_calls")
        limit = tools.by_name.get(op)
        return (
            sum(self.used.values()) < self.max_tools
            and (quota is None or self.used[category] < quota)
            and (
                not limit
                or limit.max_calls is None
                or seen.get(op, 0) < limit.max_calls
            )
        )

    def reserve(self, op, seen):
        if not self.allowed(op, seen):
            raise Problem("已用完工具调用预算 · " + op)
        category = self.category(op)
        self.used[category] += 1
        self.record(category, op=op, number=self.used[category])

    async def wait(self, phase, seconds, call, **fields):
        remaining = self.deadline - time.monotonic()
        timeout = min(remaining, seconds)
        if timeout <= 0:
            self.record(phase, error="turn_timeout", **fields)
            raise Deadline("turn")
        end = time.monotonic() + timeout
        timer = asyncio.timeout(timeout)
        try:
            async with timer:
                value = await call()
            if timer.expired() or time.monotonic() >= end:
                raise TimeoutError
        except (TimeoutError, httpx.TimeoutException):
            reason = (
                "turn"
                if remaining <= seconds
                and (timer.expired() or time.monotonic() >= self.deadline)
                else phase
            )
            self.record(phase, timeout_s=timeout, error=reason + "_timeout", **fields)
            raise Deadline(reason) from None
        self.record(phase, timeout_s=timeout, **fields)
        return value

    async def tool(self, op, call):
        return await self.wait("tool", self.tool_timeout(op), call, op=op)

    def tool_timeout(self, op):
        limit = self.options.tools.by_name.get(op)
        return (
            limit.timeout_s
            if limit and limit.timeout_s
            else self.options.tools.timeout_s
        )

    async def model(self, call, stage, *, prepare=None):
        settings = self.options.model
        if self.journal:
            self.attempts = max(self.attempts, self.journal.run.get("modelAttempts", 0))
        for attempt in range(settings.retries + 1):
            if self.attempts >= self.max_calls:
                raise Problem("已用完本轮模型请求预算。")
            if time.monotonic() >= self.deadline:
                self.record("model", error="turn_timeout", stage=stage)
                raise Deadline("turn")
            if prepare:
                prepare(self.attempts + 1)
            self.attempts += 1
            if self.journal:
                self.journal.run["modelAttempts"] = self.attempts
            try:
                return await self.wait(
                    "model", settings.timeout_s, call, stage=stage, attempt=attempt + 1
                )
            except (Deadline, ConnectionError, httpx.TransportError) as error:
                if (
                    (isinstance(error, Deadline) and error.phase == "turn")
                    or self.attempts >= self.max_calls
                    or attempt == settings.retries
                ):
                    raise
                self.record("retry", stage=stage, attempt=attempt + 1)

    def report(self):
        return dict(model_requests=self.attempts, **self.used, events=self.events)
