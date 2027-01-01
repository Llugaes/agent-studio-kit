"""Independent segment jobs for hosts that already persist history and leases.

The caller supplies authorized rows and a point-in-time cache for one owner.
Only the background worker calls the generator or writes through the store.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from contextvars import Context, ContextVar
from typing import NamedTuple
from uuid import uuid4

from agent_runtime import history, tracing
from agent_runtime.checkpoints import digest
from agent_runtime.providers import check_choice


_compression_step: ContextVar[tracing.Step | None] = ContextVar("compression_step", default=None)


class CachedBlock(NamedTuple):
    summaries: dict | str | None
    retry_at: float = 0
    truncated: bool = False


class SegmentQueue:
    """Schedule at most one block per owner per projection, with a shared concurrency cap.

    claim(owner, key, lease, now) atomically returns prior attempts or None.
    save(owner, key, lease, summaries, attempts, retry_at) only commits for the
    current lease. Both run off the event loop. measure(usage, elapsed_ms)
    contributes host-defined fields to each attempt, including failed ones.
    """

    def __init__(
        self, policy, *,
        claim: Callable[[str, str, str, float], list[dict] | None],
        save: Callable[[str, str, str, dict | None, list[dict], float], bool | int],
        measure: Callable[[dict | None, float], dict],
        trace_sink=None,
    ):
        if policy.mode != "segmented":
            raise ValueError("Expected segmented_history")
        self.policy = policy
        self.claim = claim
        self.save = save
        self.measure = measure
        self.trace_sink = trace_sink
        self.pending = {}

    def prepare_history(
        self, owner, rows, cached, *, generate, model=None, cache_key=digest,
        include=None, receipt=None, turn_id=None,
    ) -> dict[int, str]:
        """Return validated summaries by sequence without rendering or waiting.

        Key and generator inputs are [sequence, question, answer] triples.
        The async generator returns a chat completion with finish_reason.
        Pass a key that includes the access scope, provider and model when
        an owner can use more than one configuration.
        """
        ready = {}
        for block in history.plan(rows, self.policy):
            source = [r for r in block if include(r)] if include else block
            if not source:
                continue
            # Retain complete, previously summarized blocks when a filter was added.
            if len(source) < len(block):
                previous = cached.get(cache_key(history.material(block)))
                if previous and previous[0]:
                    source = block
            for key, part in self._missing(source, cached, cache_key, ready):
                if owner in self.pending or len(self.pending) >= self.policy.compress.parallelism:
                    continue
                if receipt is not None:
                    receipt["status"] = "pending"
                # Do not retain a request's context, tool receipts or other row metadata.
                pairs = [{k: row[k] for k in ("seq", "user", "answer")} for row in part]
                self.pending[owner] = asyncio.create_task(
                    self._run(owner, key, pairs, generate, model or self.policy.compress.model, receipt,
                              turn_id or tracing.identifiers().get("turn_id")),
                    context=Context(),
                )
        return ready

    def _missing(self, rows, cached, cache_key, ready):
        key = cache_key(history.material(rows))
        raw, retry_at, truncated = cached.get(key, CachedBlock(None))
        if raw is not None:
            try:
                data = json.loads(raw) if isinstance(raw, str) else raw
                summaries = history.validate(rows, data)
            except (ValueError, RecursionError):
                return
            ready.update((r["seq"], summaries[str(r["seq"])]) for r in rows)
        elif retry_at <= time.time():
            if truncated and len(rows) > 1:
                middle = len(rows) // 2
                yield from self._missing(rows[:middle], cached, cache_key, ready)
                yield from self._missing(rows[middle:], cached, cache_key, ready)
            else:
                yield key, rows

    async def _run(self, owner, key, rows, generate, model, receipt, turn_id):
        try:
            with tracing.turn(self.trace_sink, turn_id):
                with tracing.step("compression", first=rows[0]["seq"], last=rows[-1]["seq"]) as trace:
                    # Hosts can override compress with the original five positional arguments.
                    token = _compression_step.set(trace)
                    try:
                        cost = await self.compress(owner, key, rows, generate, model)
                    finally:
                        _compression_step.reset(token)
                    trace.meta.update(applied=bool(cost and cost["accepted"]))
            if receipt is not None:
                if cost is None:
                    receipt.update(status="claimed_elsewhere")
                else:
                    receipt.update(status="finished", **cost)
        except Exception:
            if receipt is not None:
                receipt.update(status="unavailable")
            logging.getLogger(__name__).warning("History job unavailable, keeping original answers")
        finally:
            self.pending.pop(owner, None)

    async def drain(self):
        # A cancelled waiter must not discard usage from a live provider call.
        await asyncio.gather(*(asyncio.shield(task) for task in self.pending.values()))

    async def compress(self, owner, key, rows, generate, model, *, trace=None):
        if trace is None:
            trace = _compression_step.get()
        lease = uuid4().hex
        now = time.time()
        attempts = await asyncio.to_thread(self.claim, owner, key, lease, now)
        if attempts is None:
            return None
        usage = None
        truncated = False

        async def candidate(material):
            nonlocal usage, truncated
            if trace:
                trace.capture(material=material)
            response = await generate(material)
            usage = response.get("usage")
            if trace:
                trace.meta.update(provider_response_id=response.get("id"))
                trace.capture(usage=usage)
            choice = response["choices"][0]
            truncated = choice["finish_reason"] == "length"
            check_choice(choice)
            if choice["finish_reason"] != "stop":
                raise ValueError("Incomplete summary")
            if model is not None and response.get("model", model) != model:
                raise ValueError("Unexpected summary model")
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Expected summary JSON text")
            return content

        started = time.monotonic()
        try:
            summaries = await history.compress(rows, candidate)
            if trace:
                trace.capture(summary=summaries)
        except Exception:
            summaries = None
            logging.getLogger(__name__).warning("Invalid history summary, keeping original answers")
        elapsed = round((time.monotonic() - started) * 1000, 3)
        cost = {
            **self.measure(usage, elapsed),
            "first": rows[0]["seq"], "last": rows[-1]["seq"], "at": now, "ms": elapsed,
            "accepted": summaries is not None, "truncated": truncated,
        }
        retry = time.time() + min(3600, self.policy.compress.retry_s * 2 ** min(len(attempts), 7))
        saved = await asyncio.to_thread(
            self.save, owner, key, lease, summaries, [*attempts, cost], retry
        )
        if not saved:
            cost["accepted"] = False
        return cost
