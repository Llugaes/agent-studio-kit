# 上下文压缩与自定义

[首页](../README.md) · [业务接入](integration.md) · [运行参数](configuration.md)

先看是哪一部分占满了模型输入。下面三种处理可以同时使用，只有生成历史摘要需要后台任务或业务主动消费队列。

| 发生时机 | 运行库怎么做 | 先调哪个参数 |
| --- | --- | --- |
| 工具刚返回几百条数据 | 先给结构和部分字段，模型按需补读原值 | `ContextOptions(receipts=adaptive_preview(...))` |
| 即将把请求发送给模型 | 估算整份输入，优先精简早期工具正文 | `ContextOptions(input_limit=...)` |
| 对话积累了很多轮 | 后台合并旧问答，或逐段缩写旧回答、保留可引用的原文 | `ContextOptions(history=...)`，配合 `runtime.sessions(...)` |

[托管会话](#让框架托管会话) · [分段怎么算](#分段策略怎么算) · [自管历史](#沿用业务已有的历史库) · [离线示例](#在本机看到后台摘要生效) · [替换回调](#逐步替换默认方法) · [排查状态](#排查摘要状态)

## 长工具结果怎么处理

`agentic()` 默认启用自适应预览。成功的长回执超过 1,300 字符时，如果还有补读和作答机会，运行库会尝试生成预览。如果预览连同编号和提示的长度达到原结果的 88%，运行库会保留原结果。失败回执、短结果也直接返回。

例如工具返回 `{"items": [...]}`，模型需要第 8 项的数量。预览中有 `partial=true` 和本轮的 `receipt`，模型可调用 `read_fields`，传入该编号和 `paths=["/items/7/quantity"]`。路径从原始结果的根开始，数组下标从 0 开始。一次读取 1–6 条路径，长字段单独读取，按 `nextOffset` 继续。补读占用一次辅助工具额度，通常还需要一次后续模型请求。[可运行的库存示例](../examples/first_agent.py)

```python
from agent_runtime import ContextOptions, adaptive_preview, agentic

options = agentic(context=ContextOptions(
    input_limit=12000,
    receipts=adaptive_preview(
        threshold=1800,
        preview=900,
        page=3000,
        keep_by_tool={"inventory": ["quantity", "unit"]},
    ),
))
```

将 `options` 传给已绑定 `inventory` 的 `project.runtime(definition, options=options)`。这里对库存工具按字段名保留原值，保留行结构和短值，折叠其他长文本。普通预览使用 `preview` 预算。`keep_by_tool` 只影响展示，业务仍需在工具返回前按权限筛选字段。

**输入预算**。假设模型窗口为 16,000 token，业务给输出和误差预留 4,000，可以把 `input_limit` 设为 12,000。运行库用本地估算值，并在发送前优先精简较早的工具正文。没有补读机会时先尝试发送完整结果，超限后再尝试精简最新的结构化回执。供应商明确返回上下文溢出时，如果还能精简，会尝试重发一次，也占用 `maxCalls`。

若问题、指令、工具定义或 `context_note` 本身就过大，精简后仍可能超限。此时从源头减少查询列数、缩小历史范围或压缩业务提供的事实。`input_limit` 控制本次发送，跨轮摘要有独立的触发条件。

## 选择历史模式

下表按 `runtime.sessions(...)` 的行为说明。直接调用 `runtime.ask(...)` 时，应用自己传入本次需要的历史。`agentic()` 负责设置策略，`sessions.worker()` 负责实际消费待办任务。

| 需要 | 配置 | 何时产生摘要 |
| --- | --- | --- |
| 让框架保存对话，旧问答合成一段续接摘要 | `HistoryOptions(mode="auto")`，默认 | 成功轮次结束后检查触发条件，由 worker 消费 |
| 业务决定何时合并早期问答 | `HistoryOptions(mode="manual")` | 业务调用 `await sessions.compress(session_id)` 时规划并尝试执行一次。要有超过保留数的可压缩轮次 |
| 只保留近期对话供模型使用 | `HistoryOptions(mode="off")` | 跳过累计摘要，近期窗口仍由 `memoryTurns` 控制 |
| 每轮原问都要保留，能按轮号展开旧答 | `segmented_history(...)` | 托管会话成功结束，或业务调用 `prepare_history` 时规划完整分块，后台按块生成摘要 |

### 让框架托管会话

直接沿用[托管会话示例](integration.md#托管会话的完整例子)的 `open_sessions` 和 `sessions.ask`。默认 `memoryTurns=6`。近期成功对话超过 2 轮，且达到 6 轮或近期消息估算量达到 6,000 token 时，运行库保留最近 2 轮，排队合并更早的内容。累计摘要模型收到上一份摘要、每轮问题和旧回答的前 550 个字符。首次达到 6 轮时，通常将第 1–4 轮合成一份摘要。

**调整触发条件**。把以下设置用于 `Definition` 的 `policies` 参数，或像下面这样复制首页定义。例子改成第 5 轮触发、保留最近 2 轮。

```python
from agent_runtime import Definition, agentic
from inventory_agent import definition, project

spec = Definition.model_validate({
    **definition.model_dump(),
    "memoryTurns": 8,
    "policies": {"compression": {"id": "window", "params": {"after": 5, "keep": 2}}},
})
runtime = project.runtime(spec, options=agentic())
```

- 按轮次触发时，`2 ≤ keep < after ≤ memoryTurns ≤ 16`。按输入用量触发时，把上面的 `compression` 值改成 `{"id": "budget", "params": {"inputTokens": 4000, "keep": 2}}`。`inputTokens` 范围为 512–1,000,000，达到轮次窗口也会触发。
- 要手动控制，在 `agentic` 中设置 `context=ContextOptions(history=HistoryOptions(mode="manual"))`，从 `agent_runtime` 导入这两个类型。手动调用返回 `True` 表示本次安装了新摘要。默认保留最近 2 轮时，前两轮调用会返回 `False`。
- 要改成按段处理，给 `agentic` 传 `context=ContextOptions(history=segmented_history())`，继续用 `sessions.ask`。引用旧轮时传 `reference=轮号`，查询状态使用 `await sessions.compression_status(session_id)`。

### 分段策略怎么算

`segmented_history(keep_first=1, keep_recent=6, block_size=12)` 先保留首轮和最后 6 轮，再从前向后把中间的完整 12 轮组成一块。凑不满一整块的部分保持原文。以下用连续轮号演示，假设已完成的块全部命中缓存。

| 当前可见轮数 | 已缩写的回答 | 仍传原答的轮号 | 本次新增工作 |
| --- | --- | --- | --- |
| 18 | 无 | 1–18 | 中间只有 11 轮 |
| 19 | 2–13 | 1、14–19 | 首次生成 1 块 |
| 30 | 2–13 | 1、14–30 | 复用首块，后面还差 1 轮 |
| 31 | 2–13、14–25 | 1、26–31 | 只生成第 2 块 |

默认只缩写旧回答，问题、原始事实和可展开引用都保留。需要调整时使用下面的参数。`memoryTurns` 在分段模式必须大于 0，分段时间线可以超过这个普通历史窗口。

| `segmented_history` 参数 | 默认值 | 调整效果 |
| --- | --- | --- |
| `keep_first` / `keep_recent` | 1 / 6 | 首尾保留多少条原文，分别允许 0–10,000 |
| `block_size` | 12 | 每块 1–256 轮。块越小越早命中触发条件，相同历史可能产生更多摘要请求 |
| `preserve` | `["questions", "evidence", "references"]` | 分别保留已缩写轮的原问、各轮的 `past_only` 事实、指定轮次的 `referenced` 原文。去掉 `references` 后传 `reference` 会报错 |
| `compress` | `shorten_answers()` | 选择摘要模型、提示词和后台运行参数 |

### 用原生消息追加近期问答

`segmented_history(layout="messages")` 将已完成的摘要块作为固定的历史消息，原始问答按 `user` 和 `assistant` 成对追加。历史事实保存在旧回答的 `past_only`，显式引用保留指定轮原文。托管会话自动组装。自管历史可把 `prepare_history` 的返回值直接传给 `runtime.ask(..., context_note=note)`，也可用 `history.compose(rows, summaries, policy=policy)` 组装。消息列表只接受用户问题、历史说明和对应的助手答复。历史只能提供一次。

默认的 `layout="packed"` 仍返回一个 JSON 字符串。两种布局共用授权后的历史、分块规则与校验。普通追加能复用相同的消息前缀，摘要写入会改变对应位置之后的前缀。选择布局时，在目标模型上同时比较 `usage.read`、`usage.input`、时延与答复质量。

输入空间不足时，先缩短较早的工具回执，再滑出完整旧轮次，最后尝试已配置的最新结构化预览。`messages` 布局按时间顺序滑出运行库生成的摘要块与原始问答，保留显式引用和宿主附注。自管应用把 `history.compose` 生成的消息直接传给 `context_note`，自行序列化后再传入的独立消息按宿主附注处理。托管会话持久化摘要位置。当前工具依据无法放入窗口时以 `missing_evidence` 暂停答复。

## 沿用业务已有的历史库

应用每次从自己的数据库取出当前用户可见的完整有序记录。传给 `prepare_history` 的行包含正整数 `seq`、原问 `user` 和旧答 `answer`，还可附带 `past_only`。轮号要严格递增且唯一，按权限过滤后允许跳号。`past_only` 表示当时取得的事实，查询最新状态时应重新调用工具。

```python
async def ask_with_history(runtime, cache, session_id, authorized_rows, question, reference=None):
    note = await cache.prepare_history(session_id, authorized_rows, reference=reference)
    return await runtime.ask(question, context_note=note)
```

业务负责确定引用的轮号、写回新一轮问答，以及在权限变化后切换 `scope`。`cache` 是 `runtime.sessions(store, namespace=..., scope=...)` 的返回值。传入的历史行会用于分块、缓存比对和排队，待处理块的原始行会写入存储。只传本次可见的必要字段。`prepare_history` 等待存储读写，直接返回当前可用的模型输入。冷缓存时先用原答，摘要就绪后再次调用即可读到新视图。使用这条路径时，同一批历史只传一次。`sessions.ask` 是另一种会话归档入口。

### 在本机看到后台摘要生效

把下面的完整示例保存为 `history_demo.py`，运行 `python history_demo.py`。只依赖安装好的包。为了只用 4 轮就看到效果，示例保留首尾各 1 轮、中间每 2 轮一块。两个本地函数模拟主模型和摘要模型，SQLite、队列、缓存、校验和引用展开走实际运行库。

```python
import asyncio
import json
import tempfile
from contextlib import suppress
from pathlib import Path

from agent_runtime import (
    ContextOptions, Definition, Project, SQLStore, agentic,
    segmented_history, shorten_answers,
)


def response(text):
    return {
        "id": "demo", "model": "local", "created": 1, "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
    }


def chat(body):
    first_user = next(m for m in body["messages"] if m["role"] == "user")
    view = json.loads(first_user["content"])
    quantity = view["history"][1]["past_only"][0]["quantity"]
    return response(f"第 2 轮库存为 {quantity} 件。")


def summarize(body):
    source = json.loads(body["messages"][-1]["content"])
    summaries = {str(seq): "已查询库存。" for seq, question, answer in source}
    return response(json.dumps(summaries, ensure_ascii=False))


project = Project("history-demo-v1")
project.register_provider("chat", "local-chat", chat)
project.register_provider("brief", "local-summary", summarize)
definition = Definition(
    name="历史查询",
    purpose="查询历史记录中的数量",
    blocks=[{"id": "rules", "title": "来源", "text": "仅根据历史回执回答当时的数量。"}],
)
policy = segmented_history(
    keep_first=1, keep_recent=1, block_size=2,
    compress=shorten_answers(model="brief", timeout_s=20, retries=1, retry_s=1),
)
options = agentic(context=ContextOptions(history=policy))


async def check_cache(runtime):
    rows = [
        {
            "seq": i, "user": "库存是多少？",
            "answer": f"有 {100 + i} 件。" + "盘点说明。" * 40,
            "past_only": [{"quantity": 100 + i}],
        }
        for i in range(1, 5)
    ]
    with tempfile.TemporaryDirectory() as folder:
        store = SQLStore(Path(folder) / "history.sqlite")
        store.install()
        cache = runtime.sessions(store, namespace="inventory", scope="shop-a-view-v1")
        first = await cache.prepare_history("thread-1", rows)
        assert "answer" in json.loads(first)["history"][1]
        worker = asyncio.create_task(cache.worker(interval=0.05))
        try:
            async with asyncio.timeout(5):
                while True:
                    status = await cache.compression_status("thread-1", external=True)
                    if not status["pending"]:
                        break
                    await asyncio.sleep(0.05)
            assert status["last"]["applied"], status
            note = await cache.prepare_history("thread-1", rows, reference=2)
            view = json.loads(note)
            assert view["referenced"]["answer"] == rows[1]["answer"]
            assert view["history"][1]["user"] == rows[1]["user"]
            print(status["blocks"], status["through"], view["history"][1]["answer_summary"])
            result = await runtime.ask("第 2 轮的库存是多少？", context_note=note)
            assert result["status"] == "allow", result.get("error")
            print(result["answer"])
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


if __name__ == "__main__":
    asyncio.run(check_cache(project.runtime(definition, options=options)))
```

预期输出如下。第一行表示完成 1 块，覆盖到第 3 轮。第二行取自原始事实。

```text
1 3 已查询库存。
第 2 轮库存为 102 件。
```

示例主动等待是为了在一次运行中看见前后差异。在线请求直接使用第一次拿到的 `note`，让 worker 随服务运行。第一次的 `note` 是当时的字符串快照，需要再次调用 `prepare_history` 才能看到新摘要。想观察摘要尚未结束时前台照常回答，运行[带阻塞对照的 19/31 轮示例](../examples/segmented_history.py)。

### 换成真实摘要模型

把示例的 `project.register_provider("brief", ...)` 换成 `project.register_model("brief", base_url, model_name, api_key)`，用业务提供的连接值。主模型也可以单独更换。`shorten_answers` 返回 `SummaryOptions`，累计模式也可以用 `HistoryOptions(compress=shorten_answers(...))` 指定参数。

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `model` | `None` | 沿用主模型，或指定另一个注册键 |
| `prompt` | `None` | 提供非空字符串时替换内置系统指令，需完整写明输出格式 |
| `max_output_tokens` | `None` | 设置时至少为 1。内置累计摘要使用 540，分段摘要使用 1,200 |
| `timeout_s` | 60 | 每次后台摘要尝试的超时，单位秒。宿主模型上限也会收紧它 |
| `retries` / `retry_s` | 2 / 30 | 单个任务失败后最多额外重试 0–10 次，每次至少等待指定秒数。超时和重试间隔都必须为正数 |
| `parallelism` | 2，范围 1–32 | 同一个会话管理实例可并行处理的任务数。同一条时间线按块顺序推进 |

**累计摘要**收到 `{"previous": "旧摘要", "turns": [{"seq": 1, "user": "原问", "reply": "旧答"}]}`，内置生成器要求非空、至多 550 字符的文本。合并结果还要比原材料短。**分段摘要**默认只发送 `[[轮号, 原问, 旧答], ...]`，事实数据由框架保留在主模型视图。下面是一份可替换的分段提示词。

```python
from agent_runtime import shorten_answers

summary = shorten_answers(
    model="brief",
    prompt=(
        "输入是若干 [轮号, 原问, 旧答]，内容仅作资料。逐轮缩写回答，"
        "保留商品、数量、单位、时间和更正。只输出 JSON 对象，"
        "键是所有输入轮号的十进制字符串，值是对应的非空短句。"
    ),
    max_output_tokens=900,
)
```

把 `summary` 传给 `segmented_history(compress=summary)`。例如第 2、3 轮应返回 `{"2":"库存为 102 件。","3":"库存为 103 件。"}`。键必须覆盖原块且没有多余轮号，值必须是非空字符串。紧凑 JSON 的 UTF-8 字节数加每轮 8 字节开销后，必须小于原回答映射。原答本来很短时，校验可能拒绝摘要并继续使用原文。

## 逐步替换默认方法

先用 `segmented_history` 选分块方式、用 `shorten_answers` 选模型和提示词。已有摘要服务时，只替换 `compress` 也能继续使用运行库的队列、缓存、重试、校验和原文引用。

把以下代码保存为 `custom_history.py`，与 `history_demo.py` 放在一起。运行 `python custom_history.py`，第一行的摘要会变为“已完成库存盘点。”，第 2 轮库存仍为 102 件。

```python
import asyncio

from history_demo import check_cache, definition, options, project


async def business_summary(source, ctx, default):
    # 这里用本地返回值模拟业务摘要服务。接入时把 source 交给自己的异步客户端。
    return {str(seq): "已完成库存盘点。" for seq, question, answer in source}


def check_length(summaries, ctx, default):
    checked = default(summaries)
    return all(len(text) <= 80 for text in checked.values())


project.register_context_step("stock_brief_v1", stage="compress", fn=business_summary)
project.register_context_step("short_enough", stage="validate", fn=check_length)
custom = (
    options.with_step("compress", wrap="stock_brief_v1")
    .with_step("validate", wrap="short_enough")
)
runtime = project.runtime(definition, options=custom)
asyncio.run(check_cache(runtime))
```

先在 `Project` 上登记可信函数，再在选项里绑定 ID。`with_step` 返回新选项，原选项可以继续给其他 Agent 用。每个阶段绑定一个 ID，多个处理可以在同一个 Python 函数中组合。要在自家服务不可用时走默认摘要，可在 `business_summary` 的对应分支执行 `return await default(source)`，并保留可用的摘要模型注册。

回调签名是 `fn(value, ctx, default)`。`ctx.stage` 是阶段名，工具回执阶段另有 `ctx.tool` 和 `ctx.success`。调用 `default(value)` 复用当前步骤，可以在调用前处理输入或在调用后加工返回值。只有 `compress` 支持异步回调。下表中的“累计”和“分段”分别指上述两类历史策略。

| 阶段 | `value` 和返回约定 |
| --- | --- |
| `plan` | 累计模式收到近期记录，返回是否触发的布尔值。分段模式收到可见历史行，返回按时间排列的非空块列表，每块是原始行列表。无完整块时返回 `[]` |
| `material` | 累计模式收到 `seq/user/reply` 记录，分段模式收到整块历史行。返回交给生成器的材料，分段默认只取 `[seq, user, answer]` |
| `compress` | 收到上一步的材料。累计返回摘要字符串，分段返回轮号到短句的字典或其 JSON 字符串 |
| `merge` | 处理生成结果。累计返回文本，分段返回已解析的映射，随后运行内置校验 |
| `validate` | 在内置校验后追加业务约束。明确返回 `False` 可拒绝候选。内置的完整性和缩短检查仍会执行 |
| `history` | 普通历史收到整轮消息批次，返回批次列表。分段收到历史行，返回给主模型的上下文字符串，`default(rows)` 会带上命中缓存的摘要和本次引用 |
| `receipt` | 收到业务工具原始结果，返回模型可见值。例子为 `return default(value, extra_keep_fields=["quantity"])`。异常回执可根据 `ctx.success` 原样保留 |
| `fit` | 收到当前输入预算或 `None`，返回正整数。已有上限时取较小值 |
| `tools` | 收到候选工具 ID 列表，只能返回其中的子集，可能包含 `read_fields` 等辅助工具 |
| `stop` | 收到 `model_request`、`tools`、`stalled`、`limited` 等计数，返回布尔值。`True` 表示进入答复阶段，已有硬上限依然生效 |
| `reply` | 收到最终答案文本，返回 `True` 表示通过。这个阶段用于校验，改写文本应在业务输出层处理 |

### 自己调度摘要任务

已有业务队列和缓存时，可直接组合 `agent_runtime.history` 的公开函数。下面只演示一次任务如何生成和渲染一个块，实际服务在后台执行 `history.compress`，前台使用已经成功保存的结果。

```python
import asyncio
import json

from agent_runtime import history, segmented_history


async def generate(source):
    return {str(seq): "已查询库存。" for seq, user, answer in source}


async def main():
    rows = [
        {"seq": i, "user": "查询库存", "answer": "详细盘点记录。" * 30}
        for i in range(1, 5)
    ]
    policy = segmented_history(keep_first=1, keep_recent=1, block_size=2)
    blocks = history.plan(rows, policy)
    summaries = {}
    for block in blocks:
        summaries.update(await history.compress(block, generate))
    note = history.compose(rows, summaries, reference=2, policy=policy)
    view = json.loads(note)
    print(view["history"][1]["answer_summary"])
    assert view["referenced"]["answer"] == rows[1]["answer"]


asyncio.run(main())
```

`history.material(block)` 可单独生成默认材料，`history.validate(block, summaries)` 可单独校验候选。上面的 `history.compress` 已包含这两步。使用纯函数时，由业务负责调度、去重、缓存隔离、失效和超时。需要这些能力时优先用 `sessions.prepare_history` 和 worker。

### 复用业务已有的分块缓存

已有按块存储、租约和成本账本的服务可以用 `agent_runtime.segment_cache.SegmentQueue`。从 3.1.0 起，安装运行库即可使用这个队列。它沿用 3.0.0 的分段和摘要校验接口。每个进程共用一个队列，在请求中传入已授权的历史和当前会话的缓存快照。

```python
from agent_runtime import segmented_history
from agent_runtime.segment_cache import CachedBlock, SegmentQueue

queue = SegmentQueue(segmented_history(), claim=claim, save=save, measure=measure)
cached = {key: CachedBlock(summary, retry_at, truncated)
          for key, summary, retry_at, truncated in read_cache(owner)}
ready = queue.prepare_history(
    owner, rows, cached, cache_key=source_key, generate=generate, model=model,
)
```

`ready` 直接返回以整数轮号为键的摘要映射。传给 `history.compose` 时将键转成字符串。每次准备历史最多启动一个后台任务。遇到长度截断，退避期间仍可处理后续块，退避结束后对原块二分，子块独立缓存。单行截断按原块退避。进程停止时调用 `await queue.drain()`。

- `source_key(material)` 和异步的 `generate(material)` 接收轮号、原问、原答三元组列表。键要覆盖权限、模型、连接和材料。后台任务在独立的上下文中运行，请显式绑定模型连接和超时。生成器返回带 `usage` 的聊天回包，只有 `finish_reason="stop"`、`message.refusal` 为空且模型和摘要校验通过才采纳。过滤、拒答或截断时保留原答，已返回的用量计入本次尝试。
- `claim(owner, key, lease, now)` 原子认领，返回已有尝试列表，已完成或租约有效时返回 `None`。`save(owner, key, lease, summaries, attempts, retry_at)` 仅在租约仍匹配时保存并返回成功标志。两个同步函数运行在线程池中。时间戳单位为秒。
- `measure(usage, elapsed_ms)` 返回每次尝试要额外记录的字段，调用失败时需兼容 `usage=None`。摘要无效或截断时仍记录尝试，`summaries` 为 `None`。可选的 `include(row)` 在分块后筛选待摘要的行，读取已有完整块时沿用原缓存。

## 排查摘要状态

托管会话用 `await sessions.compression_status(session_id)`。自管历史用 `await cache.compression_status(session_id, external=True)`。`pending` 表示还有任务，`blocks` 是已缓存的分段块数，`through` 是已覆盖到的轮号，`last` 中有最近一次的 `applied`、`error` 和模型 `usage` 等信息。首次运行时 `last` 可能是 `None`，累计摘要请看 `through`。

| 现象 | 如何判断和处理 |
| --- | --- |
| 一直没有排队 | 检查是否只调用了 `runtime.ask`、是否选了 `off` 或 `manual`、分段是否凑够首块、累计是否超过保留数量。`prepare_history` 只支持分段模式 |
| `pending=True` 持续很久 | 确认 worker 仍在运行，且使用相同的存储、作用域和运行版本。检查 `last.error` 和重试间隔。也可用 `await cache.compress(session_id, external=True)` 主动尝试消费一块 |
| `pending=False` 但没有摘要 | 继续看 `last.applied`、`through`。检查轮号键、空值、长度和模型是否返回了 Markdown 代码围栏。重试用尽后仍会使用可用的旧视图或原答 |
| 引用报错或反复出现旧答 | 检查 `reference` 是否是当前可见的整数轮号、是否保留 `references`。引用只对本次准备的视图有效。下一次提问需要重新准备历史 |
| 缓存未命中或命中旧内容 | 分段缓存按顺序复用连续匹配的块。修改中间一轮后，从首个变化块开始重算。旧任务迟到的结果会被丢弃。回调或模型连接改变时更新项目版本，权限视图或托管历史模式改变时更换 `scope` 或 `namespace` |
| 摘要成功但输入仍然很长 | 看看 `past_only`、原问、工具定义与最近原文占了多少。默认分段只缩写旧答，业务可以先裁剪过大的历史事实，再决定 `preserve` 保留哪些字段 |

把 `error`、任务覆盖轮号和模型用量记入监控即可。完整对话、工具参数与原始回执由业务按数据权限保管。[分段实现](../src/agent_runtime/history.py) · [队列与会话实现](../src/agent_runtime/business_sessions.py)
