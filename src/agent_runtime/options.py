"""Public, serializable controls. Definitions refer to trusted project callbacks by ID."""

import inspect
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .registry import CatalogMap

Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=10000)]
Rule = Literal["reuse_stable_reads", "finish_on_no_progress", "reserve_final_answer"]
Stage = Literal[
    "history",
    "plan",
    "material",
    "compress",
    "validate",
    "receipt",
    "fit",
    "tools",
    "stop",
    "reply",
    "merge",
]
steps = CatalogMap("runtime_steps")
stable_tools = CatalogMap("stable_tools")


class Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, validate_assignment=True, validate_default=True
    )


class ModelOptions(Settings):
    timeout_s: Seconds = 60
    retries: int = Field(0, ge=0, le=5)
    max_output_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0, le=2)


class ToolLimit(Settings):
    max_calls: Count | None = None
    timeout_s: Seconds | None = None
    parallelism: int | None = Field(None, ge=1, le=4)


def reuse_stable_reads():
    return "reuse_stable_reads"


def finish_on_no_progress():
    return "finish_on_no_progress"


def reserve_final_answer():
    return "reserve_final_answer"


class ToolOptions(Settings):
    timeout_s: Seconds = 30
    business_calls: Count | None = None
    helper_calls: Count | None = None
    skill_calls: Count = Field(default=4, exclude_if=lambda v: v == 4)
    skill_mode: Literal["individual", "catalog"] = Field(default="individual", exclude_if=lambda v: v == "individual")
    by_name: dict[str, ToolLimit] = Field(default_factory=dict)
    rules: list[Rule] = Field(default_factory=lambda: [reserve_final_answer()])


class ReceiptOptions(Settings):
    threshold: int = Field(1300, ge=500, le=32000)
    preview: int = Field(1150, ge=250, le=8000)
    page: int = Field(3500, ge=500, le=12000)
    stable: bool = False
    prioritize: bool = True
    keep_by_tool: dict[str, list[str]] = Field(default_factory=dict)


def adaptive_preview(**settings):
    return ReceiptOptions(**settings)


class SummaryOptions(Settings):
    model: str | None = Field(None, min_length=1)
    prompt: str | None = Field(None, min_length=1)
    max_output_tokens: int | None = Field(None, ge=1)
    timeout_s: Seconds = 60
    retry_s: Seconds = 30
    retries: int = Field(2, ge=0, le=10)
    parallelism: int = Field(2, ge=1, le=32)


def shorten_answers(**settings):
    return SummaryOptions(**settings)


class HistoryOptions(Settings):
    mode: Literal["auto", "manual", "off", "segmented"] = "auto"
    layout: Literal["packed", "messages"] = Field(default="packed", exclude_if=lambda v: v == "packed")
    keep_first: Count = 1
    keep_recent: Count = 6
    block_size: int = Field(12, ge=1, le=256)
    compress: SummaryOptions = Field(default_factory=SummaryOptions)
    preserve: list[Literal["questions", "evidence", "references"]] = Field(
        default_factory=lambda: ["questions", "evidence", "references"]
    )


def segmented_history(**settings):
    return HistoryOptions(mode="segmented", **settings)


class ContextOptions(Settings):
    input_limit: int | None = Field(None, ge=128)
    receipts: ReceiptOptions | None = Field(default_factory=ReceiptOptions)
    history: HistoryOptions = Field(default_factory=HistoryOptions)


class RuntimeOptions(Settings):
    turn_timeout_s: Seconds = 180
    model: ModelOptions = Field(default_factory=ModelOptions)
    tools: ToolOptions = Field(default_factory=ToolOptions)
    context: ContextOptions = Field(default_factory=ContextOptions)
    steps: dict[Stage, str] = Field(default_factory=dict)

    def with_step(self, stage, *, wrap):
        return RuntimeOptions.model_validate(
            {
                **self.model_dump(exclude_unset=True),
                "steps": {**self.steps, stage: wrap},
            }
        )


def agentic(**settings):
    """Opt in to bounded calls, adaptive receipts and a reserved answer opportunity."""
    return RuntimeOptions(**settings)


class RuntimeLimits(Settings):
    """Optional hard ceilings supplied by the host, never by a serialized definition."""

    turn_timeout_s: Seconds | None = None
    model_timeout_s: Seconds | None = None
    tool_timeout_s: Seconds | None = None
    max_calls: int | None = Field(None, ge=1)
    max_tools: Count | None = None
    parallelism: int | None = Field(None, ge=1)
    input_limit: int | None = Field(None, ge=128)


@dataclass(frozen=True)
class StepContext:
    stage: str
    tool: str | None = None
    success: bool = True


def apply_step(options, stage, value, default, *, tool=None, success=True):
    key = options.steps.get(stage) if options else None
    if not key:
        return default(value)
    result = steps[(stage, key)](value, StepContext(stage, tool, success), default)
    if stage != "compress" and inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("Only compression callbacks may be asynchronous")
    return result


def _overlay(base, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _overlay(base[key], value)
        else:
            base[key] = value
    return base


def resolve(definition, project, options):
    """Merge explicit fields only. Preserve the old definition fingerprint when unused."""
    defaults = project.defaults if project else None
    limits = project.limits if project else None
    supplied = options if options is not None else definition.options
    if supplied is None and defaults is None and limits is None:
        return {}
    sources = {}
    values = {}
    for label, layer in (
        ("project", defaults),
        ("definition", definition.options),
        ("agent", options),
    ):
        if layer is None:
            continue
        validated = RuntimeOptions.model_validate(layer)
        explicit = validated.model_dump(exclude_unset=True)
        # Wire-compatible defaults are omitted from serialized v3 definitions.
        # An explicitly supplied default still overrides an earlier options layer.
        if "tools" in explicit:
            for name in {"skill_calls", "skill_mode"} & validated.tools.model_fields_set:
                explicit["tools"][name] = getattr(validated.tools, name)
        if "history" in explicit.get("context", {}) and "layout" in validated.context.history.model_fields_set:
            explicit["context"]["history"]["layout"] = validated.context.history.layout
        _overlay(values, explicit)

        def mark(data, prefix="", source=label):
            for name, value in data.items():
                path = prefix + name
                if isinstance(value, dict):
                    mark(value, path + ".")
                else:
                    sources[path] = source

        mark(explicit)
    config = RuntimeOptions.model_validate(values)
    if limits:

        def cap(target, field, limit, path):
            current = getattr(target, field)
            if limit is not None and (current is None or current > limit):
                setattr(target, field, limit)
                sources[path] = "host"

        cap(definition, "maxCalls", limits.max_calls, "maxCalls")
        cap(definition, "maxTools", limits.max_tools, "maxTools")
        cap(definition, "parallelism", limits.parallelism, "parallelism")
        cap(config, "turn_timeout_s", limits.turn_timeout_s, "turn_timeout_s")
        cap(config.model, "timeout_s", limits.model_timeout_s, "model.timeout_s")
        cap(config.tools, "timeout_s", limits.tool_timeout_s, "tools.timeout_s")
        cap(config.context, "input_limit", limits.input_limit, "context.input_limit")
        cap(
            config.context.history.compress,
            "timeout_s",
            limits.model_timeout_s,
            "context.history.compress.timeout_s",
        )
        for name, item in config.tools.by_name.items():
            if item.timeout_s is not None:
                cap(
                    item,
                    "timeout_s",
                    limits.tool_timeout_s,
                    "tools.by_name." + name + ".timeout_s",
                )
    definition.options = config
    return sources
