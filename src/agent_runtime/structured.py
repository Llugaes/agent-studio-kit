"""Select one structured output transport without changing the host validator."""

from pydantic_ai import NativeOutput, ToolOutput
from .providers import Problem


def settings_for(adapter, defaults, provider):
    settings = {**defaults, **provider}
    extra = {**defaults.get("extra_body", {}), **provider.get("extra_body", {})}
    mode = getattr(adapter, "mode", "tool")
    if isinstance(getattr(adapter, "output_type", None), NativeOutput) and mode == "tool":
        mode = "native"
    phase = getattr(adapter, "constraint_phase", "always")
    if phase not in ("always", "final") or phase == "final" and mode == "tool":
        raise Problem("分阶段约束仅用于原生结构化输出。")
    if mode not in ("tool", "native", "ebnf"):
        raise Problem("未知的结构化输出模式。")
    grammar = getattr(adapter, "ebnf", None)
    if grammar is not None:
        if "ebnf" in extra and extra["ebnf"] != grammar:
            raise Problem("重复指定了不同的 EBNF。")
        extra["ebnf"] = grammar
    for field in ("response_format", "ebnf", "json_schema", "regex"):
        if field in settings:
            if field in extra and extra[field] != settings[field]:
                raise Problem("结构化输出参数冲突。")
            extra[field] = settings.pop(field)
    constraints = extra.keys() & {"response_format", "ebnf", "json_schema", "regex"}
    if len(constraints) > 1:
        raise Problem("一个请求只能使用一种输出约束。")
    if mode == "ebnf":
        if not isinstance(extra.get("ebnf"), str) or not extra["ebnf"].strip():
            raise Problem("EBNF 模式需要提供非空文法。")
    elif mode == "native":
        if constraints and constraints != {"response_format"}:
            raise Problem("原生 JSON Schema 模式与其他文法互斥。")
        if "response_format" in extra:
            fmt = extra["response_format"]
            if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
                raise Problem("原生模式需要 JSON Schema。")
    elif adapter and constraints:
        raise Problem("请在输出协议中显式选择 native 或 ebnf 模式。")
    if extra:
        settings["extra_body"] = extra
    return mode, phase, settings


def output_type_for(output, mode, sequential):
    if mode != "tool":
        if isinstance(output, ToolOutput):
            raise Problem("原生输出不能同时使用输出工具。")
        if isinstance(output, NativeOutput):
            return output
        return NativeOutput(output, template=False)
    if sequential and not isinstance(output, ToolOutput):
        return ToolOutput(output, name="final_result", sequential=True)
    return output


def prepare_wire(body, mode):
    # Pydantic AI performs the same decoding and validation for both native modes.
    # Only replace its generated schema for providers accepting a host grammar.
    if mode == "ebnf":
        body.pop("response_format", None)
        if not body.get("ebnf"):
            raise Problem("未发送 EBNF 约束。")
    if mode == "native":
        fmt = body.get("response_format") or {}
        if fmt.get("type") != "json_schema" or not (fmt.get("json_schema") or {}).get("schema"):
            raise Problem("未发送 JSON Schema 约束。")
