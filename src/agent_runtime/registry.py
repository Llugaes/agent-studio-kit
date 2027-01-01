"""Project-local bindings for v3 definitions. The legacy host has its own default catalog."""

from collections.abc import Callable, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal
from .tracing import TraceSink

_active = ContextVar("kit_project", default=None)


class CatalogMap(MutableMapping):
    """Keep existing imports bound to a stable handle, never replace a process global."""

    def __init__(self, name, defaults=None):
        self.name = name
        self.defaults = defaults or {}
        self.legacy = deepcopy(self.defaults)

    def _data(self):
        state = _active.get()
        if state is None:
            return self.legacy
        if self.name not in state.tables:
            state.tables[self.name] = deepcopy(self.defaults)
        return state.tables[self.name]

    def __getitem__(self, key):
        return self._data()[key]

    def __setitem__(self, key, value):
        self._data()[key] = value

    def __delitem__(self, key):
        del self._data()[key]

    def __iter__(self):
        return iter(self._data())

    def __len__(self):
        return len(self._data())

    def copy(self):
        return self._data().copy()


def tool_results(events, tool, *, arguments=None):
    """Select successful results from this validation's events, in completion order."""
    from .checkpoints import digest

    results = []
    for event in events:
        if event.get("op") != tool or event.get("kind") not in ("local", "mcp", "workflow"):
            continue
        if event.get("progress") in ("duplicate", "invalid") or "result" not in event:
            continue
        actual = event.get("args", {})
        if arguments and any(k not in actual or digest(actual[k]) != digest(v) for k, v in arguments.items()):
            continue
        value = event["result"]
        if isinstance(value, dict) and (value.get("error") or value.get("success") is False or value.get("ok") is False):
            continue
        results.append(value)
    return results


@dataclass(frozen=True)
class OutputContract:
    """Typed Pydantic AI output. validate may raise MissingEvidence or pydantic_ai.ModelRetry."""

    output_type: type
    text: Callable[[Any], str]
    render: Callable[[Any, str], Any]
    validate: Callable = lambda output, events: output
    encode: Callable = lambda text, history: text
    settings: dict = field(default_factory=lambda: {"max_tokens": 2200})
    mode: Literal["tool", "native", "ebnf"] = "tool"
    ebnf: str | None = None
    constraint_phase: Literal["always", "final"] = "always"


@dataclass
class _State:
    revision: str
    observe: Callable | None
    authorize: Callable | None
    trace_sink: TraceSink | None = None
    tables: dict = field(default_factory=dict)

    def snapshot(self):
        # Callables and SDK clients are host-owned. Registrations replace whole entries.
        return _State(
            self.revision,
            self.observe,
            self.authorize,
            self.trace_sink,
            {key: table.copy() for key, table in self.tables.items()},
        )


@contextmanager
def bind(state):
    token = _active.set(state)
    try:
        yield
    finally:
        _active.reset(token)


def notify(event, **attrs):
    state = _active.get()
    if state and state.observe:
        try:
            from .tracing import identifiers
            state.observe(event, **{**identifiers(), **attrs})
        except Exception:  # noqa: BLE001 - diagnostic observers cannot change execution
            # Diagnostic failures must never cause a write to be repeated.
            import logging

            logging.getLogger(__name__).warning("Observer failed at %s", event)


def permitted(op):
    state = _active.get()
    return not state or not state.authorize or state.authorize(op) is True


def check_access(op):
    if not permitted(op):
        from .providers import AccessDenied

        raise AccessDenied("Host denied tool access")


class Project:
    """Build one published project revision. New definitions use a new runtime snapshot."""

    def __init__(self, revision, *, observe=None, authorize=None, defaults=None, limits=None, trace_sink=None):
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Expected a nonempty host revision")
        from .options import RuntimeLimits, RuntimeOptions

        self._state = _State(revision, observe, authorize, trace_sink)
        self.defaults = RuntimeOptions.model_validate(defaults) if defaults is not None else None
        self.limits = RuntimeLimits.model_validate(limits) if limits is not None else None

    def register_context_step(self, key, *, stage, fn):
        from typing import get_args
        from .options import Stage, steps

        with bind(self._state):
            if (stage not in get_args(Stage) or not isinstance(key, str) or not key.strip()
                    or not callable(fn) or (stage, key) in steps):
                raise ValueError("Invalid or duplicate runtime step")
            steps[stage, key] = fn

    def register_provider(self, key, model, send, *, settings=None):
        """Sync or async send(request) -> Chat Completions response. Keep secrets in the host."""
        from .providers import CUSTOM, models

        with bind(self._state):
            if not key or not model or not callable(send) or key in models():
                raise ValueError("Invalid or duplicate provider")
            CUSTOM[key] = {"model": model, "send": send, "settings": deepcopy(settings or {})}

    def register_contract(self, key, contract):
        from .automation import contract_settings, contracts

        with bind(self._state):
            if (
                not key
                or key in contracts
                or not hasattr(contract, "output_type")
                or not all(
                    callable(getattr(contract, name, None))
                    for name in ("validate", "encode", "render", "text")
                )
                or not isinstance(getattr(contract, "settings", None), dict)
            ):
                raise ValueError("Invalid or duplicate contract")
            contracts[key] = deepcopy(contract)
            contract_settings[key] = deepcopy(contract.settings)

    def register_tool(self, op, name, description, fn, *, access, parallel_safe=False, stable=False, progress_key=None):
        from .kit_runtime import register_tool

        with bind(self._state):
            if access is None:
                raise ValueError("Explicit access required")
            if progress_key is not None and (not stable or not callable(progress_key)):
                raise ValueError("A progress key requires a stable read and a callable")
            if stable and access != "read":
                raise ValueError("Only read tools can be stable")
            result = register_tool(op, name, description, fn, access=access, parallel_safe=parallel_safe)
            if stable:
                from .options import stable_tools
                stable_tools[op] = progress_key if progress_key is not None else True
            return result

    def register_model(self, *args, **kwargs):
        from .kit_runtime import register_model

        with bind(self._state):
            return register_model(*args, **kwargs)

    async def register_mcp(self, *args, **kwargs):
        from .kit_runtime import register_mcp

        with bind(self._state):
            return await register_mcp(*args, **kwargs)

    async def register_stdio(self, *args, **kwargs):
        from .kit_runtime import register_stdio

        with bind(self._state):
            return await register_stdio(*args, **kwargs)

    def register_mcp_tool(
        self, op, *, server, name, description, schema, invoke, access, parallel_safe=False, stable=False, progress_key=None
    ):
        """Bind a discovered tool with host-owned transport and authorization."""
        from jsonschema import Draft202012Validator
        from pydantic import TypeAdapter

        from . import automation, resources
        from .graph import ID

        TypeAdapter(ID).validate_python(op)
        Draft202012Validator.check_schema(schema)
        if not server or not name or not callable(invoke) or access not in ("read", "allow", "approve"):
            raise ValueError("Invalid MCP binding")
        if progress_key is not None and (not stable or not callable(progress_key)):
            raise ValueError("A progress key requires a stable read and a callable")
        if (parallel_safe or stable) and access != "read":
            raise ValueError("Only reads may run concurrently or be reusable")
        with bind(self._state):
            if op in automation.available() or op in (
                "load_groups",
                "discover_mcp",
                "context_edit",
                "read_receipt",
                "read_fields",
                "final_result",
            ):
                raise ValueError("Duplicate or reserved tool")
            if stable:
                from .options import stable_tools
                stable_tools[op] = progress_key if progress_key is not None else True
            endpoint = "host_" + op
            resources.servers[endpoint] = {"name": server, "invoke": invoke}
            resources.tools[op] = {
                "server": endpoint,
                "name": name,
                "access": access,
                "schema": deepcopy(schema),
                "description": description,
                "parallelSafe": parallel_safe,
            }

    def catalog(self):
        from .automation import available

        with bind(self._state):
            return available()

    def runtime(self, definition, *, model=None, allow_remote=False, options=None):
        from .kit_runtime import AgentRuntime

        return AgentRuntime(definition, model=model, allow_remote=allow_remote, project=self, options=options)
