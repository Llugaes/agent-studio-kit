# 把 Agent 接入 Python 业务

[首页](../README.md) · [运行参数](configuration.md) · [上下文压缩](context.md)

本文使用 `leap-agent-studio-runtime 3.3.0`。如果只想验证工具调用，先运行[首页的离线库存助手](../README.md#跑通第一个-agent)。下面的真实模型示例可以单独运行。

[安装](#1-安装到项目环境) · [真实模型和工具](#2-连接模型并注册业务工具) · [会话](#3-决定谁保存对话) · [审批与状态](#4-处理工具权限与结果) · [排错](#5-常见接入问题)

## 1. 安装到项目环境

先用 `python --version` 确认 Python ≥ 3.12。空目录可以这样创建虚拟环境。

| 系统 | 创建 | 激活 |
| --- | --- | --- |
| macOS / Linux | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `python -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

临时试用时直接运行 `python -m pip install "leap-agent-studio-runtime==3.3.0"`。业务项目把依赖写入 `pyproject.toml`。已有项目只需把下面的依赖项加入原数组。空目录验证可以把整段保存为 `pyproject.toml`，其中 `py-modules = []` 表示这个练习项目只安装依赖。

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "inventory-assistant"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "leap-agent-studio-runtime==3.3.0",
]

[tool.setuptools]
py-modules = []
```

```sh
python -m pip install .
python -m pip check
python -c "import agent_runtime; print(agent_runtime.__version__, agent_runtime.__file__)"
```

确认版本为 `3.3.0`，路径位于当前环境的 `site-packages`。使用 PostgreSQL 存储会话时，将依赖改成 `"leap-agent-studio-runtime[postgres]==3.3.0"`。SQLite 使用标准库。

## 2. 连接模型并注册业务工具

给启动脚本的进程提供三个环境变量。变量名由本示例选定，应用也可以从自己的配置系统取值。

| 变量 | 填什么 |
| --- | --- |
| `MODEL_BASE_URL` | Chat Completions 基础地址。保留版本路径，例如 `https://api.openai.com/v1`。运行库追加 `/chat/completions`。远端使用 HTTPS，本机可用 `http://127.0.0.1:8000/v1` |
| `MODEL_NAME` | 服务端支持工具调用的模型 ID，直接使用网关上配置的名称 |
| `MODEL_API_KEY` | 由服务端注入的密钥。下面的代码允许无需认证的本机服务省略此变量 |

将下面的代码存为 `service.py`。示例使用真实模型和两条本地库存数据。接入业务时，用你自己的查询替换 `inventory` 函数体。

```python
import asyncio
import os

from agent_runtime import Definition, ModelOptions, Project, ToolLimit, ToolOptions, agentic


async def inventory(sku: str) -> dict:
    quantities = {"A001": 27, "B002": 0}
    return {"sku": sku, "quantity": quantities.get(sku), "unit": "件"}


def build_runtime():
    project = Project("inventory-v1")
    project.register_model(
        "chat",
        os.environ["MODEL_BASE_URL"],
        os.environ["MODEL_NAME"],
        os.getenv("MODEL_API_KEY", ""),
    )
    project.register_tool(
        "inventory", "查库存", "按 SKU 返回当前库存。quantity 为 null 表示未知。",
        inventory, access="read", parallel_safe=True,
    )
    definition = Definition(
        name="库存助手",
        purpose="查询商品库存",
        model="chat",
        blocks=[{
            "id": "stock",
            "title": "库存口径",
            "text": "用 inventory 查询库存。缺少 SKU 时先追问。0 表示售罄，null 表示未知。",
        }],
        abilities=[project.catalog()["inventory"]],
        maxCalls=4,
        maxTools=3,
    )
    options = agentic(
        turn_timeout_s=60,
        model=ModelOptions(timeout_s=20, max_output_tokens=600),
        tools=ToolOptions(
            timeout_s=8,
            by_name={"inventory": ToolLimit(timeout_s=3, max_calls=2)},
        ),
    )
    return project.runtime(definition, options=options)


async def main():
    runtime = build_runtime()
    result = await runtime.ask("A001 还有几件？")
    if result["status"] == "allow":
        print(result["answer"])
    else:
        print(result["status"], result.get("error"))
    print(result["runtime"])


if __name__ == "__main__":
    asyncio.run(main())
```

运行 `python service.py`。先核对答案有 27 件，再看 `result["runtime"]["business"]` 是否记录了这次工具调用。把问题改成查询 `B002` 和 `C003`，检查模型能否区分零库存与查不到商品。模型可以自行选择是否调用工具，注册工具只提供调用能力。如果业务必须有查询依据，再核对 `result["events"]` 中 `op` 为 `inventory` 的成功回执，或配置回复检查。

### 每个对象放在哪里

1. **应用启动时**构建 `Project`。`"inventory-v1"` 是业务给这一组连接、工具实现和回调指定的版本。`"chat"` 是本地模型键，`MODEL_NAME` 是网关实际识别的名称。也可以用 `register_provider(key, model, send)` 接已有 SDK，`send(request)` 接收含 `model`、`messages`、`stream=False` 的请求字典，返回 Chat Completions 响应字典，支持同步和异步函数。
2. **定义 Agent 时**选择已注册的工具。`register_tool` 从带类型标注的函数签名生成参数结构。`abilities` 决定模型能看到哪些候选能力，`blocks` 中已启用的 `text` 组成指令。一个项目可以构建多个 Agent。
3. **构建运行实例时**可以传 `Definition`、字典或 JSON 文件路径。实例持有定义和注册表快照。变更模型连接、工具或回调实现后，更新项目版本，重新构建实例。运行中直接改 `runtime.definition` 会触发版本检查。
4. **请求到达时**复用实例，在异步函数里执行 `await runtime.ask(text)`。由服务端识别调用者和可访问的数据，在工具内检查 SKU 等参数对应的资源权限。需要按请求拦截工具时，`Project(..., authorize=fn)` 接受同步 `fn(op)`，只有返回 `True` 才允许调用。并发请求应从各自的请求上下文取得身份。

如需接入 MCP，先通过 `await project.register_mcp(...)` 或 `await project.register_stdio(...)` 建立绑定，按返回的“远端名称 → 本地工具 ID”从 `project.catalog()` 选择能力，并在 `project.runtime(..., allow_remote=True)` 显式允许远端能力。工具已有自己的传输层时可用 `register_mcp_tool`。参数和校验见 [Project](../src/agent_runtime/registry.py) 与 [连接实现](../src/agent_runtime/kit_runtime.py)。

## 3. 决定谁保存对话

| 业务情况 | 每次请求怎么调用 |
| --- | --- |
| 单次问答 | `await runtime.ask(text)`，读取本次返回的 `answer` |
| 应用只保留短历史 | 保存每个成功结果的 `messages`，按时间顺序组成列表，下一次传 `runtime.ask(text, history=batches)`。每一项是整轮消息列表，最多传 16 轮，运行库再取最后 `memoryTurns` 轮 |
| 需要持久化、请求去重、写操作审批或自动累计摘要 | 用下面的 `runtime.sessions(...)`，让运行库在业务提供的存储里保存状态 |
| 已有自己的历史表、权限过滤或引用体系 | 按[已有历史接入](context.md#沿用业务已有的历史库)生成 `context_note`，由业务保存本轮新消息 |

### 托管会话的完整例子

把下面的文件保存为 `conversation.py`，和首页的 `inventory_agent.py` 放在一起，运行 `python conversation.py`。先用离线模型验证同一个请求重试时返回原结果。接入真实服务时，可改为导入上文的 `build_runtime` 并调用它。

```python
import asyncio
import tempfile
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from agent_runtime import SQLStore
from inventory_agent import runtime


@asynccontextmanager
async def open_sessions(agent, store, scope):
    sessions = agent.sessions(store, namespace="inventory", scope=scope)
    worker = asyncio.create_task(sessions.worker(interval=1))
    try:
        yield sessions
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


async def main():
    with tempfile.TemporaryDirectory() as folder:
        store = SQLStore(Path(folder) / "chat.sqlite")
        store.install()
        async with open_sessions(runtime, store, "shop-a-view-v1") as sessions:
            args = ("conversation-7", "request-1", "A001 还有多少件？")
            first = await sessions.ask(*args)
            again = await sessions.ask(*args)
            assert first["status"] == "allow" and again == first
            print(first["seq"], first["answer"])
            print(await sessions.compression_status("conversation-7"))


if __name__ == "__main__":
    asyncio.run(main())
```

输出第一行是 `1 A001 库存为 27 件。`。第二次提交相同请求沿用第 1 轮。只有一轮历史时默认摘要状态为 `pending=False`。

- **存储**。示例退出时删除临时数据库。常驻服务使用持久文件路径或 PostgreSQL 连接串。`SQLStore` 要求文件型 SQLite，建表时执行一次 `store.install()`。已有数据库适配层可实现 [SessionStore](../src/agent_runtime/session_store.py) 的原子 `edit` 和待处理任务查询 `pending`。
- **生命周期**。将 `open_sessions` 放在服务启动与关闭流程中，按作用域复用，在请求处理函数里调用 `sessions.ask`。后台任务使用同一作用域和运行版本消费摘要队列。只做单轮问答时省去这一层即可。
- **隔离**。`namespace` 标识应用或数据集，`scope` 标识服务端确认的可见范围，`session` 标识会话。权限视图变化时切换 `scope`。对会话和请求的读取、恢复、审批都应重新核对调用者权限。
- **重试**。`request` 标识一次逻辑提问。网络重试复用同一个值，下一条新消息分配新值。同一请求 ID 更换问题、同一会话还有未完成请求时会产生冲突。先用 `await sessions.inspect(session, request)` 确认状态。

新请求同时绑定 `reference` 和可选的 `input_key`。宿主从已授权的稳定业务输入生成一个 1 至 512 字符的非空键，例如 `await sessions.ask("s", "r", "还有多少？", reference=2, input_key="warehouse-east:A001")`。引用轮次要求分段历史。重试时保留原键，改动任一绑定项会抛出 `agent_runtime.business_sessions.Conflict`。动态时间、刷新后的余额等 `context` 内容默认沿用首次请求。旧存档缺少输入指纹时按原问题比对，切换业务目标请使用新请求 ID。

## 4. 处理工具权限与结果

`register_tool(..., access=...)` 需要显式声明权限。可用 `runtime.sessions(..., access={"inventory": "deny"})` 在会话层进一步限制。

| 值 | 用途 |
| --- | --- |
| `read` | 只读查询，可直接用于 `runtime.ask`。仅并行安全的工具才设置 `parallel_safe=True` |
| `approve` | 写入前等待业务审批，通过托管会话执行 |
| `allow` | 业务允许自动执行的操作，通过托管会话记录执行结果 |
| `deny` | 禁止执行。模型也不应看到的工具可直接从 `abilities` 中去掉 |

先判断 `result["status"]`，再读取对应字段。

| 状态 | 下一步 |
| --- | --- |
| `allow` | 返回 `answer`。输出契约另可提供 `reply`。托管会话返回 `seq` |
| `hold` / `error` | 回复策略拦截或单轮执行失败。检查 `error`、`events` 和 `runtime`，只把通过检查的答案交给用户 |
| `pending` | 向有权限的审批人展示 `tool`、`arguments`，将决定绑定到返回的 `action`。调用 `await sessions.decide(session, request, action, approve=True, actor=actor)`，拒绝时传 `False` |
| `unknown` | 写调用发出后结果不确定。先从业务系统核对最终状态，再以实际工具结果调用 `await sessions.reconcile(session, request, action, actor=actor, result=actual)`。直接重放写入可能产生重复副作用 |
| `interrupted` | 排除错误后使用原运行版本 `await sessions.resume(session, request)`。如果已有执行者，等其结束或租约到期 |
| `rejected` / `cancelled` | 该请求已结束。新问题使用新请求 ID |

写工具可以从 `operation_key.get()`（从 `agent_runtime` 导入 `operation_key`） 取得本次操作标识，作为下游幂等键。审批人的 `actor` 来自业务认证。绑定、参数校验、权限或会话冲突也可能直接抛出异常，服务入口需要处理异常和返回状态两种情况。

托管结果及 `inspect` 的 `actions` 逐项返回写工具名 `tool`、幂等标识 `action` 和执行状态 `state`。只读查询的列表为空。等待审批、拒绝或执行前取消为 `not_executed`，调用在途或结果待核对为 `unknown`，工具已返回或宿主已核对为 `done`。业务成功由宿主按下游回执确认。取消只终止后续处理，已经完成的动作仍为 `done`。旧存档从已有动作日志补全列表。

用 `turn_id` 关联同一请求的运行尝试。每次运行结束会触发 `on_turn_end` 和追踪步骤 `finish`。托管状态提交后另发 `on_session_status` 和 `session_status` 步骤，包含审批等待、拒绝、取消、恢复后的结果。查询和存档重放静默。诊断回调按尽力交付处理，恢复时以 `inspect` 为准。业务按请求统计最终结果，按实际模型请求统计消耗，前台采纳哪条答复由应用记录。

## 结构化答复与工具共用

下例适用于宿主已确认本轮必查 A001 的情况。动态目标应从本轮授权输入获取，避免并发请求共用可变目标。`tool_results` 从当前校验收到的事件中筛选工具名及指定参数，按完成顺序返回有效结果，跳过参数错误、重复提示和带失败标志的回执。工具自定义状态、对象和字段语义由宿主核对。示例保留库存 0、已查询且无记录的 null。允许直接回答的场景可跳过必查校验。

`MissingEvidence` 以 `status="hold"`、`stop_reason="missing_evidence"` 结束本次请求，宿主可追问或人工处理。只有模型能根据现有信息修正时才抛 `ModelRetry`。

已有 `OutputContract` 默认用 `final_result`。需要供应商原生 JSON Schema 时，给协议设置 `mode="native"`。SDK 通过 Pydantic AI 的 `NativeOutput` 生成 `response_format`。也可以直接交给协议 `NativeOutput(Reply)`，或在原生模式用 `settings["response_format"]` 传完整的 JSON Schema 参数。宿主始终按自己的输出类型校验结果。

```python
from pydantic import BaseModel
from pydantic_ai import ModelRetry
from agent_runtime import OutputContract, MissingEvidence, tool_results

class Reply(BaseModel):
    quantity: int | None

def stock_validator(sku):
    def check(output, events):
        reads = tool_results(events, "inventory", arguments={"sku": sku})
        if not reads or reads[-1].get("sku") != sku or "quantity" not in reads[-1]:
            raise MissingEvidence("缺少目标商品的本轮查询结果")
        if output.quantity != reads[-1]["quantity"]:
            raise ModelRetry("请依据本轮库存查询的 quantity 作答。")
        return output
    return check

project.register_contract("stock_reply", OutputContract(
    output_type=Reply,
    mode="native",
    constraint_phase="final",
    validate=stock_validator("A001"),
    text=lambda output: output.model_dump_json(),
    render=lambda output, text: output.model_dump(),
))
definition.contract = "stock_reply"
```

示例适用于必须先查库存的提问，假设工具返回含 `quantity` 的字典。对允许空字段的合同，让 `text` 返回完整 JSON 文本，`reply` 保留对象和 `null`。模型达到输出上限时本次调用失败。字段关系、必查工具和证据有效性由业务在 `validate` 检查。

| `constraint_phase` | 请求行为 |
| --- | --- |
| `"always"`，默认 | 每次同时传约束和可用工具。先用只有工具才知道的随机值核对模型确实能选工具 |
| `"final"` | 工具阶段由模型决定是否查询。工具用完、达到收尾条件或剩最后一次机会时，只发送输出约束。若模型提前返回文本，丢弃草稿，用本轮已知内容再请求一次受约束答复 |

两阶段都受模型次数和时限约束。只需查询一次时，设置 `ToolOptions(business_calls=1)` 并给 `maxCalls` 至少留两次。无工具可用时直接按约束作答。用 `stop_reason` 检查收尾原因，例如何时用完预算（`budget`）或连续没有进展（`no_progress`）。

支持 EBNF 的服务可用 `mode="ebnf", ebnf=grammar`，或在该模式下用 `settings={"extra_body": {"ebnf": grammar}}`。运行库将文法放在请求顶层，输出仍需是能解码为协议类型的 JSON。一次只能启用一种约束，同时指定 EBNF 和 JSON Schema 会报错。切换前应在目标服务验证文法生效、必查工具、直接答复和截断行为。

## 5. 常见接入问题

| 现象 | 先检查什么 |
| --- | --- |
| 导入失败或读到了旧版本 | 比对上面的 `__file__` 与 `python -m pip show leap-agent-studio-runtime`，确认安装与启动使用同一解释器 |
| 模型未连接，或接口返回 404 | `Definition.model` 必须是注册键。核对基础地址，避免重复追加 `/chat/completions` |
| 提示某工具“不在已注册的能力目录中” | 在构建这个实例的同一个 `Project` 上注册工具，再用它的 `catalog()` 选择能力。只复制 `Definition` 会带走工具描述，函数实现需要重新注册 |
| 模型没有调用工具 | 核对 `abilities`、函数参数、模型的工具调用支持和 `runtime.explain()`。默认保留最后一次模型请求用于答复，`maxCalls=1` 时会直接收尾 |
| 工具超时、调用次数与预期不符 | 对照[参数表和实际计数](configuration.md)，将整轮剩余时间、单工具限制、字段补读与模型重试一起计算 |
| 聊了多轮却没有摘要 | 对照[压缩排查表](context.md#排查摘要状态)，核对入口、触发条件、后台任务与 `external` 参数 |

从旧版 `agent-studio-runtime` 迁移时，两个发行包都会安装到 `agent_runtime` 目录。请先替换依赖来源，更新锁文件和构建步骤，在干净环境中重新安装。检查旧代码用到的示例工具、技能和专用组件。从 3.0.0 起，项目工具目录初始为空，需要业务显式注册模型与工具。
