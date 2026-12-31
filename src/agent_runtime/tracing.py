"""Turn and step correlation. Only an explicit host sink receives payload copies."""

import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from uuid import uuid4

from opentelemetry import trace


@dataclass(frozen=True)
class TraceSink:
    """Synchronous hooks. Select on metadata, redact an isolated copy, then enqueue."""

    write: Callable[[dict], None]
    select: Callable[[dict], bool] = lambda meta: True
    redact: Callable[[dict], dict] = lambda record: record


_current: ContextVar[tuple[dict, TraceSink | None] | None] = ContextVar("agent_trace", default=None)
_log = logging.getLogger(__name__)


def identifiers():
    current = _current.get()
    return current[0] if current else {}


@contextmanager
def turn(sink, turn_id=None):
    identity = {"turn_id": turn_id or uuid4().hex}
    token = _current.set((identity, sink))
    try:
        yield identity["turn_id"]
    finally:
        _current.reset(token)


class Step:
    def __init__(self, kind, fields):
        parent = identifiers()
        self.meta = {**parent, "step_id": uuid4().hex, "kind": kind, **fields}
        if "step_id" in parent:
            self.meta["parent_step_id"] = parent["step_id"]
        self.payload = None
        self.sink: TraceSink | None = None
        current = _current.get()
        if current and current[1]:
            try:
                if current[1].select(dict(self.meta)):
                    self.sink = current[1]
                    self.payload = {}
            except Exception:
                _log.warning("Trace selection failed")

    def capture(self, **values):
        if self.payload is not None:
            try:
                self.payload.update(deepcopy(values))
            except Exception:
                self.payload = None
                _log.warning("Trace snapshot unavailable")

    def finish(self, span, start):
        self.meta["ms"] = round(1000 * (time.monotonic() - start), 3)
        for name, value in self.meta.items():
            if name != "provider_response_id" and isinstance(value, (str, int, float, bool)):
                span.set_attribute("studio." + name, value)
        if self.payload is not None and self.sink is not None:
            try:
                record = self.sink.redact({**self.meta, **self.payload})
                if record is not None:
                    self.sink.write(record)
            except Exception:
                _log.warning("Trace delivery failed")


@contextmanager
def step(kind, **fields):
    start = time.monotonic()
    item = Step(kind, fields)
    current = _current.get()
    identity = {key: item.meta[key] for key in ("turn_id", "step_id") if key in item.meta}
    token = _current.set((identity, current[1] if current else None))
    try:
        with trace.get_tracer("studio.agent").start_as_current_span(
            "agent." + kind, record_exception=False, set_status_on_exception=False
        ) as span:
            try:
                yield item
            except BaseException as exc:
                item.meta.setdefault("error", type(exc).__name__)
                raise
            finally:
                item.finish(span, start)
    finally:
        _current.reset(token)
