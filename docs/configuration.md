# 运行参数与生效顺序

[首页](../README.md) · [业务接入](integration.md) · [上下文压缩](context.md)

以下默认值以 3.3.2 的 `project.runtime(definition, options=agentic())` 为准。项目默认值、定义选项、实例选项和宿主上限全部省略时，运行库沿用兼容模式，`runtime.explain()["options"]` 为 `None`。新项目建议显式传入 `agentic()`，这样可以直接核对超时、预算和执行记录。

| 想控制什么 | 设置位置 |
| --- | --- |
| 一次提问最多用多久、一次模型请求最多用多久 | `agentic(turn_timeout_s=90, model=ModelOptions(timeout_s=25))` |
| 一轮最多请求几次模型、用几次工具 | `Definition(..., maxCalls=5, maxTools=4)` |
| 所有业务工具的默认超时、某个慢工具的例外 | `ToolOptions(timeout_s=8, by_name={"inventory": ToolLimit(timeout_s=3)})` |
| 某个工具最多调用两次 | `ToolLimit(max_calls=2)`，放在 `by_name` 中，以工具 ID 为键 |
| 给工具结果补读留出额度 | `ToolOptions(business_calls=3, helper_calls=1)`，同时给 `maxTools` 和 `maxCalls` 留足空间 |
| 输入窗口、工具预览、历史摘要 | `ContextOptions(input_limit=..., receipts=..., history=...)` |
| 业务配置可以调整到什么上限 | `Project(..., limits=RuntimeLimits(...))` |

## 一份可以核对的配置

在[首页离线示例](../README.md#跑通第一个-agent)旁新建 `settings_demo.py`，运行 `python settings_demo.py`。本例将服务允许的单次模型请求上限设为 20 秒，Agent 申请 25 秒。观察哪个值最终生效。

```python
import asyncio

from agent_runtime import (
    ContextOptions, ModelOptions, Project, RuntimeLimits, ToolLimit, ToolOptions,
    adaptive_preview, agentic, finish_on_no_progress, reserve_final_answer,
    reuse_stable_reads,
)
from inventory_agent import definition, demo_model, inventory

project = Project(
    "stock-settings-v1",
    defaults=agentic(model=ModelOptions(timeout_s=15, retries=1)),
    limits=RuntimeLimits(model_timeout_s=20, max_tools=4),
)
project.register_provider("chat", "demo", demo_model)
project.register_tool(
    "inventory", "查库存", "按 SKU 查询库存", inventory,
    access="read", parallel_safe=True, stable=True,
)

spec = definition.model_copy(deep=True)
spec.maxCalls = 5
spec.maxTools = 6
spec.parallelism = 2
spec.options = agentic(model=ModelOptions(timeout_s=18))

options = agentic(
    turn_timeout_s=90,
    model=ModelOptions(timeout_s=25, max_output_tokens=1200),
    tools=ToolOptions(
        timeout_s=8,
        business_calls=3,
        helper_calls=1,
        by_name={"inventory": ToolLimit(timeout_s=3, max_calls=2, parallelism=1)},
        rules=[reuse_stable_reads(), finish_on_no_progress(), reserve_final_answer()],
    ),
    context=ContextOptions(
        input_limit=12000,
        receipts=adaptive_preview(keep_by_tool={"inventory": ["quantity", "unit"]}),
    ),
)
runtime = project.runtime(spec, options=options)
report = runtime.explain()
print(report["options"]["model"])
print(report["sources"]["model.timeout_s"], report["maxTools"])
print(report["tools"]["inventory"])
result = asyncio.run(runtime.ask("A001 还有多少件？"))
print(result["status"], result["answer"])
print(result["runtime"])
```

应看到 `timeout_s=20`、`retries=1`，来源 `host`，`maxTools=4`。库存工具的单次上限为 3 秒，最多调用 2 次，同一时刻最多执行 1 次。`result["runtime"]` 中本次实际使用了 2 次模型请求、1 次业务工具、0 次辅助工具。

### 同一个值写在多处怎么办

1. 先取 `agentic()` 的默认值，再依次合并 `Project(defaults=...)`、`Definition.options`、`project.runtime(..., options=...)` 中显式设置的字段。字典逐键合并，列表整体替换。实例只写 `timeout_s` 时，项目里的 `retries=1` 仍生效。用 `options.model_dump(exclude_unset=True)` 可查看这一层显式给出的值。
2. `tools.by_name` 的非空单项值覆盖工具通用设置。工具键必须是当前 Agent 已绑定的 `op` 或框架认可的辅助工具 ID。`keep_by_tool` 只能引用已绑定的能力。
3. 宿主最后应用 `RuntimeLimits`。本例模型超时按 15 → 18 → 25 → 20 秒生效。`runtime.explain()["sources"]` 的 `project`、`definition`、`agent`、`host` 分别对应以上来源，`preset` 标记部分预设字段。报告只列出有记录的来源，最终配置看 `options` 及顶层字段。
4. 执行时还有剩余时间和剩余次数的限制。`explain()` 显示配置上限，`result["runtime"]` 显示本次实际消耗。修改配置后重新构建运行实例。

## Agent 定义

`Definition` 用驼峰字段名。`agentic()` 等选项对象用下划线字段名。必填项是 `name`、`purpose`、`blocks`。工具和模型连接由 `Project` 提供。

| 字段 | 默认值或范围 | 含义 |
| --- | --- | --- |
| `name`、`purpose` | 1–90、1–500 字符 | 名称和用途。发送给模型的具体指令写在 `blocks[].text` |
| `blocks` | 1–32 段 | 每段含唯一 `id`、`title`、`text`，`enabled` 默认 `True`。启用的指令与常驻技能合计最多 42,000 字符 |
| `model` | `"chat"` | 已注册的模型键。实例构建参数 `model=` 可以改选另一个已注册键 |
| `abilities` | `[]`，最多 42 项 | 常用写法为 `[project.catalog()["inventory"]]`。可以绑定本地工具、MCP、技能及工作流 |
| `maxCalls` | 8，1–16 | 每轮前台实际模型请求上限。模型重试、嵌套推理和额外的模型检查都会消耗次数。后台摘要单独统计 |
| `maxTools` | 7，0–24 | 每轮顶层业务工具、辅助工具与 Skill 加载合计。设为 0 时只允许模型答复 |
| `parallelism` | 1，1–4 | 一轮中的工具并发上限。本地和 MCP 工具须声明 `parallel_safe=True` 且为安全只读操作。写操作串行执行 |
| `memoryTurns` | 6，0–16 | 普通历史的近期窗口，0 表示停用普通历史。分段模式要求大于 0，分块和保留数量另由分段策略控制 |
| `quoteToolText` | `False` | 将纯文本工具回执作为引用资料呈现给模型 |
| `contract` | `None` | 选择通过 `project.register_contract` 注册的结构化输出契约 |
| `policies`、`options` | `{}`、`None` | 按策略槽选择行为、给当前定义设置运行选项。定义格式为 `agent.v3` |

完整字段和嵌套类型见 [Definition 的 JSON Schema](../src/agent_runtime/agent.schema.json)。传给 `runtime.ask` 的问题长度为 1–5,000 字符。托管会话另可通过 `sessions.ask(..., context=...)` 传入最多 8,000 字符的业务上下文。

## 时间和模型

时间单位是秒。超时必须是有限正数，支持小数。下表中的 `model` 对应 `ModelOptions`。

| 字段 | 默认值 | 行为 |
| --- | --- | --- |
| `turn_timeout_s` | 180 | 整轮执行预算，包含排队和重试。托管请求恢复时扣除已执行时间，等待人工审批的时间另计 |
| `model.timeout_s` | 60 | 单次前台模型请求的等待上限 |
| `model.retries` | 0，范围 0–5 | 超时、连接或传输故障时允许的额外尝试次数。HTTP 错误状态、无效响应等按各自错误处理 |
| `model.max_output_tokens` | `None`，设置时 ≥ 1 | 主模型输出上限。省略时沿用契约或提供方设置，普通文本路径的基础值为 2,200 |
| `model.temperature` | `None`，设置时 0–2 | 主模型采样温度，按提供方的支持情况设置 |

假设整轮只剩 4 秒，`model.timeout_s=25`，这次请求最多再等 4 秒。整轮耗尽后停止重试。若 `maxCalls=2` 且首个请求超时重试了一次，前台已经用完两次额度。查看 `result["runtime"]["events"]` 中的 `error`，用 `model_timeout`、`tool_timeout`、`turn_timeout` 区分触发原因。同步函数或远端写操作可能在本地等待结束后继续执行。

## 工具预算和行为

| 字段 | 默认值 | 行为 |
| --- | --- | --- |
| `ToolOptions.timeout_s` | 30 | 每次业务工具实际执行的等待上限 |
| `business_calls`、`helper_calls` | 各为 `None` | 分别限制业务和辅助请求，省略时共用总额度，0 表示该类零次 |
| `skill_calls`、`skill_mode` | 4、`"individual"` | 限制按需加载次数，`"catalog"` 将动态规则聚合到 `load_skill` |
| `by_name` | `{}` | 工具 ID 到 `ToolLimit` 的映射。`timeout_s` 是该业务工具单次执行超时，`max_calls` 是每轮调用上限，`parallelism` 是该工具并发上限（1–4） |
| `rules` | `[reserve_final_answer()]` | 传入新列表时列出所有希望保留的规则。`[]` 关闭这组可选规则 |

`business_calls`、`helper_calls`、`ToolLimit.max_calls` 的取值为 0–10,000，实际还受 `maxTools` 限制。`read_fields`、`read_receipt`、`context_edit`、`discover_mcp`、`load_groups` 计入辅助请求。框架内置的字段读取等辅助操作有次数预算，业务执行超时适用于调用业务能力的阶段。

**按最常见的两条路径算次数**

| 一次提问的执行过程 | 模型 | 业务工具 | 辅助工具 | 合计工具 |
| --- | ---: | ---: | ---: | ---: |
| 模型选库存工具 → 工具返回 → 模型作答 | 2 | 1 | 0 | 1 |
| 模型选库存工具 → 收到预览 → 模型选 `read_fields` → 读出字段 → 模型作答 | 3 | 1 | 1 | 2 |

因此想走第二条路径，至少要留 `maxCalls=3`、`maxTools=2`，两类工具各能调用一次。`business_calls=3`、`helper_calls=1` 只是各自上限，若 `maxTools=3` 且先用完 3 次业务请求，辅助请求的剩余额度也为 0。

- `reserve_final_answer()` 在最后一次模型请求或总工具预算耗尽时收起业务工具，给模型一次答复机会。`maxCalls=1` 时第一次就会收尾。
- `reuse_stable_reads()` 对注册为 `access="read", stable=True` 的工具生效。同一轮请求相同工具和参数时，将第一次已授权的可见回执移到最后一次调用位置。原始问答历史保留首次回执。重复请求仍占工具次数。仅对一轮内结果可复用的查询开启。
- `finish_on_no_progress()` 在稳定读连续两次未带来新结果时引导收尾。它依据稳定读的重复请求或相同结果计数。

对结果中含动态查询词或时间戳的稳定读，可以在注册本地或 MCP 工具时传入 `progress_key=lambda result: result["matches"]`，由宿主指定有业务意义的可序列化结果。该值只参与进展判断，相同参数的复用仍按工具和参数决定。需要三条规则同时生效时传 `rules=[reuse_stable_reads(), finish_on_no_progress(), reserve_final_answer()]`。

## 按需加载 Skill

常驻 Skill 用 `Ability(kind="skill", pinned=True, ...)`，从第一步起放入系统指令。动态 Skill 默认按各自的 `op` 调用。下面的配置让模型从一个入口按 ID 加载，给读取规则和查询业务分别分配额度。

```python
from agent_runtime import Ability, ToolOptions, agentic

definition.abilities.append(Ability(
    op="stock_rule", kind="skill", name="库存口径", skillVersion=2,
    description="说明可用量如何计算", avoid="价格问题请查报价",
    body="报出可用量时同时说明单位。",
))
options = agentic(tools=ToolOptions(skill_mode="catalog", skill_calls=2, business_calls=1))
runtime = project.runtime(definition, options=options)
```

目录只列出当前可读且选中的规则。宿主在 `authorize` 和会话权限中按原始 `op` 授权。模型调用 `load_skill(skill_id="stock_rule")` 后可见正文。本轮重复请求同版本只收到提示，每次请求仍计次。用 `result["runtime"]["skill"]` 查看加载次数。新轮次按当前授权重新加载；旧的工具回执中只保留提示。常驻规则在发包前检查授权。

本地和 MCP 工具的 JSON Schema 参数错误在执行前返回字段与约束，每轮最多一次模型纠正机会。错误尝试也占工具预算，纠正要留出工具和模型次数。观察事件的 `category` 可区分 `retryable_input_error`、`upstream_failure`、`access_denied`、`pending` 和 `unknown`。写操作结果未知时用托管会话的 `reconcile` 提交已核实的结果。

## 跟踪模型、工具与压缩步骤

`Project(observe=...)` 的回调签名为 `fn(event, **attrs)`。用 `turn_id` 和 `step_id` 关联步骤。`after_model_call` 返回原始 `provider_response_id`、用量、耗时和结束原因，普通用量记录沿用散列 `responseKey`。OpenTelemetry 的 `agent.turn`、`agent.model`、`agent.tool`、`agent.fit` 和 `agent.compression` 只记录元数据。

完整快照默认关闭。需要核对发包时，给宿主指定同步回调，按元数据采样后再复制，脱敏后交给自己的队列。回调失败只影响采集。示例只记录角色和请求结构。

```python
from agent_runtime import Project, TraceSink
from queue import SimpleQueue

records = SimpleQueue()

def redact(record):
    request = record.get("request", {})
    return {
        "turn": record["turn_id"], "step": record["step_id"],
        "roles": [m["role"] for m in request.get("messages", [])],
        "tools": [t["function"]["name"] for t in request.get("tools", [])],
    }

sink = TraceSink(records.put, select=lambda meta: meta["kind"] == "model", redact=redact)
project = Project("revision-2", trace_sink=sink)
```

完整记录可以含模型请求和公开答复、工具参数和回执、裁剪前后的消息。回调应快速返回，耗时写入由宿主异步处理。自管分块队列可向 `SegmentQueue` 传入 `trace_sink`，在 `prepare_history` 传业务生成的 `turn_id`，该 ID 会传入隔离的压缩任务。

## 输入和工具预览

`ContextOptions` 同时容纳输入预算、工具回执和历史策略。三者控制不同阶段。历史参数、摘要模型和可替换步骤见[上下文压缩](context.md)。

| 字段 | 默认值与范围 | 作用 |
| --- | --- | --- |
| `input_limit` | `None`，设置时 ≥ 128 | 预留输出后可用于输入的估算 token 数。`sessions(..., input_limit=...)` 还能进一步收紧，取已设置值中的较小者 |
| `receipts` | `adaptive_preview()` | 长回执满足条件时先发预览。可显式设为 `None` 关闭这套预览 |
| `history` | `HistoryOptions(mode="auto")` | 托管会话采用累计摘要。可选 `manual`、`off`、`segmented` |

`adaptive_preview(...)` 返回 `ReceiptOptions`。以下长度单位均为字符。

| 参数 | 默认值与范围 | 作用 |
| --- | --- | --- |
| `threshold` | 1,300，500–32,000 | 结果超过该长度才尝试折叠 |
| `preview` | 1,150，250–8,000 | 普通预览内容的目标长度，外层还会带编号、提示等字段 |
| `page` | 3,500，500–12,000 | `read_fields` 一次补读的内容预算 |
| `stable` | `False` | 设为 `True` 时让 `read_fields` 常驻工具清单。工具注册的 `stable=True` 则表示查询结果在一轮内可复用 |
| `prioritize` | `True` | 普通预览优先展示工具说明中点名的字段 |
| `keep_by_tool` | `{}` | 例如 `{"inventory": ["quantity", "unit"]}`。按字段名保留原值，改用保留结构和短值的投影。字段名没有路径前缀 |

## 设置宿主上限和扩展策略

`Project(..., limits=RuntimeLimits(...))` 由服务端创建。各项默认 `None`。`turn_timeout_s`、`model_timeout_s`、`tool_timeout_s` 分别限制整轮、模型和工具。模型上限也会收紧摘要超时，工具上限也会收紧单项超时。`max_calls`、`max_tools`、`parallelism`、`input_limit` 分别约束模型次数、总工具次数、并发和输入。上限只会收紧生效值。

`Definition.policies` 可以按需选择内置策略。下面是常用组合，配置格式为 `{"槽名": {"id": "策略名", "params": {...}}}`。

| 槽名 | 可选策略举例 | 与运行参数的关系 |
| --- | --- | --- |
| `compression` | `budget`、`window`、`manual` | 调整累计摘要的触发方式与保留数量。分段模式使用自己的分块规则 |
| `context` | `recent`、`managed` | 进一步限制历史轮数，或允许模型通过 `context_edit` 管理工作上下文 |
| `tools` | `repeat` | `params.limit` 为 1–8，默认 2，与 `ToolLimit.max_calls` 共同约束 |
| `receipts` | `default`、`adaptive` | 显式绑定后优先使用该策略。`default` 给完整结果，`adaptive` 启用按需展开 |
| `discovery` | `lazy`、`service`、`domain` | 按需展示已授权的 MCP 工具 |
| `evidence` | `top` | 限制带 `hits` 字段的检索结果数量 |
| `reply` | `grounded` | 检查只读查询是否有成功回执 |
| `verification` | `claims`、`inline` | 检查结论与回执，可能触发额外模型请求或返回 `hold` |

具体约束和可选参数见[策略定义](../src/agent_runtime/policy.py)和[运行选项定义](../src/agent_runtime/options.py)。服务端还可以用 `project.register_context_step` 替换单个步骤。[回调入参与返回值](context.md#逐步替换默认方法)

## 排查一次请求

- 建好实例后看 `runtime.explain()` 的 `options`、`sources`、`tools`、`history_mode` 和 `worker_required`。后者提示自动处理历史需要的后台任务，实际启动由业务负责。
- 执行后看 `result["runtime"]` 的 `model_requests`、`business`、`helper` 和 `events`。`phase="input"` 事件会给出 `before`、`after`、`pruned`、`retried`，可定位发送前做过的精简。
- 模型返回 `finish_reason="content_filter"` 或非空的 `message.refusal` 时，当前请求以 `hold` 结束，`stop_reason` 分别为 `content_filter` 或 `refusal`。运行库丢弃该次答复和工具指令。业务方应向用户提供合适的提示，通过 `actions` 核实此前已完成的写入。自定义模型适配器须在转码前保留这些标志和 `usage`。
- 模型返回 `finish_reason` 为 `abort`、`server_interrupted`、`aborted` 或 `insufficient_system_resource` 时，即使答复或工具参数完整，运行库也会丢弃该次输出。单轮调用返回 `error`，托管请求进入 `interrupted`。自定义适配器应在解析正文前透传结束原因和用量。升级前保存的中断决策在审批或恢复时也会被拦截，可取消该请求并重新发起。
- `result["usage"]` 记录已取得的模型用量。托管会话遇到上述中断或 `finish_reason="length"` 截断时，`inspect`、恢复和取消的结果均包含该次尝试的已知用量。恢复时按新增的实际请求累计，重放已保存的决策只计原来一次。后台摘要另看 `await sessions.compression_status(session_id)` 中的 `last`。
- 要接入监控，可传 `Project(..., observe=fn)`，同步回调签名为 `fn(event, **attrs)`。重点记录 `runtime_budget`、`before_model_call`、`after_model_call`、`before_tool_call`、`after_tool_call` 和 `on_turn_end` 的状态和事件时间，用前后两个事件计算耗时。业务写入以实际结果为准，观察回调只用于记录。
