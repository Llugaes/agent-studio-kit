# Agent Studio Kit

在 Python 服务里运行能调用工具的 Agent。你提供模型、业务函数和访问权限，运行库负责模型与工具之间的循环、超时和次数限制。需要多轮对话时，可以接入会话存储，也可以把业务已有的历史交给异步摘要组件。

| 你想做什么 | 从这里开始 |
| --- | --- |
| 第一次接入，先看到工具被调用 | [从 pip 安装](#安装) · [离线跑通库存助手](#跑通第一个-agent) |
| 换成真实模型、接业务工具、保存会话、处理审批 | [业务接入指南](https://github.com/Llugaes/agent-studio-kit/blob/main/docs/integration.md) |
| 设置单次模型超时、工具调用次数、并发和整轮预算 | [参数与生效顺序](https://github.com/Llugaes/agent-studio-kit/blob/main/docs/configuration.md) |
| 控制长工具结果、保留最近几轮、接自己的摘要服务 | [上下文压缩与自定义](https://github.com/Llugaes/agent-studio-kit/blob/main/docs/context.md) |

[更新日志](https://github.com/Llugaes/agent-studio-kit/blob/main/CHANGELOG.md) · [3.3.1 运行配置](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.1/docs/configuration.md) · [分块摘要接入示例](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.1/docs/context.md)

## 安装

使用 Python 3.12 或更高版本。在已激活的虚拟环境中运行以下命令。首次使用 Python 可以先看[虚拟环境和项目依赖](https://github.com/Llugaes/agent-studio-kit/blob/main/docs/integration.md)。安装名是 `leap-agent-studio-runtime`，代码里导入 `agent_runtime`。

```sh
python -m pip install "leap-agent-studio-runtime==3.3.1"
python -m pip check
python -c "import agent_runtime; print(agent_runtime.__version__)"
```

最后一条命令应输出 `3.3.1`。如果项目已经有 `pyproject.toml`，把 `"leap-agent-studio-runtime==3.3.1"` 加到已有的 `[project].dependencies` 数组中。后续升级时修改版本、更新依赖锁，再按项目流程安装。业务仓库只需维护依赖声明和自己的代码。[PyPI 版本页](https://pypi.org/project/leap-agent-studio-runtime/3.3.1/)

## 接入验收

下载[库存验收脚本](https://github.com/Llugaes/agent-studio-kit/blob/v3.3.1/examples/check_integration.py)，安装后执行 `python -I examples/check_integration.py`。脚本核对可选工具参数、实际查询对象、结构化输出和合法空值。将宿主的模型传输传给 `await check(send, model)` 即可用合成库存验证自己的模型连接。宿主还有协议转换时，在最终发送端核对真实请求。

## 跑通第一个 Agent

把下面的代码保存为 `inventory_agent.py`。示例在本机模拟两次模型响应，第一次要求调用库存工具，第二次根据工具返回值作答。只需安装上面的包，离线运行也能看到实际的调用次数。

```python
import asyncio
import json

from agent_runtime import Definition, Project, agentic


async def inventory(sku: str) -> dict:
    stock = {"A001": 27, "B002": 0}
    return {"sku": sku, "quantity": stock.get(sku)}


def demo_model(request):
    """为这道固定问题模拟 Chat Completions 接口。"""
    last = request["messages"][-1]
    if last["role"] == "tool":
        data = json.loads(last["content"])
        answer = f"{data['sku']} 库存为 {data['quantity']} 件。"
        message = {"role": "assistant", "content": answer}
        reason = "stop"
    else:
        call = {
            "id": "call_inventory",
            "type": "function",
            "function": {"name": "inventory", "arguments": '{"sku":"A001"}'},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        reason = "tool_calls"
    return {
        "id": "demo",
        "object": "chat.completion",
        "created": 1,
        "model": request["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
    }


project = Project("inventory-v1")
project.register_provider("chat", "demo", demo_model)
project.register_tool(
    "inventory", "查库存", "按 SKU 查询库存数量，单位为件", inventory, access="read"
)

definition = Definition(
    name="库存助手",
    purpose="回答商品库存问题",
    model="chat",
    blocks=[{
        "id": "rules",
        "title": "依据",
        "text": "查库存时调用 inventory。数量为空时说明查不到。",
    }],
    abilities=[project.catalog()["inventory"]],
)
runtime = project.runtime(definition, options=agentic())


async def main():
    result = await runtime.ask("A001 还有多少件？")
    if result["status"] != "allow":
        raise RuntimeError(result.get("error") or result["status"])
    print(result["answer"])
    counts = result["runtime"]
    print("模型请求", counts["model_requests"], "业务工具", counts["business"])


if __name__ == "__main__":
    asyncio.run(main())
```

在文件所在目录运行 `python inventory_agent.py`，预期输出如下。

```text
A001 库存为 27 件。
模型请求 2 业务工具 1
```

`Project` 中注册的是业务允许使用的模型和工具。`Definition.abilities` 决定当前 Agent 具体能用哪些工具。`project.runtime(...)` 保存当时的配置和注册信息，`await runtime.ask(...)` 执行一轮。已有异步服务直接 `await`，脚本入口才需要 `asyncio.run`。

## 换成真实模型

给进程设置 `MODEL_BASE_URL`、`MODEL_NAME` 和 `MODEL_API_KEY`。无鉴权的本地服务可省略密钥。在上面的文件中，把 `project.register_provider("chat", "demo", demo_model)` 这一行替换成下面的代码。使用支持工具调用的 Chat Completions 模型，基础地址包含服务要求的版本路径，例如 `/v1`。运行库会追加 `/chat/completions`。

```python
import os

project.register_model(
    "chat",
    os.environ["MODEL_BASE_URL"],
    os.environ["MODEL_NAME"],
    os.getenv("MODEL_API_KEY", ""),
)
```

再次运行脚本。这时模型会自行选择工具和参数，答复措辞与调用次数可能变化。接入自己的库存服务时，替换 `inventory` 的函数体，在服务端核对当前用户可以查询的范围。

## 给一次请求设置上限

将创建 `runtime` 的那一行改成下面的代码。整轮最多 90 秒，单次模型请求最多 25 秒，工具默认最多 8 秒，库存工具单次最多 3 秒、每轮最多调用 2 次。

```python
from agent_runtime import ModelOptions, ToolLimit, ToolOptions

runtime = project.runtime(
    definition,
    options=agentic(
        turn_timeout_s=90,
        model=ModelOptions(timeout_s=25, retries=1),
        tools=ToolOptions(
            timeout_s=8,
            by_name={"inventory": ToolLimit(timeout_s=3, max_calls=2)},
        ),
    ),
)
print(runtime.explain()["tools"]["inventory"])
```

工具结果较长时，`agentic()` 会在预算允许时先发预览，模型可按字段补读。跨轮摘要还需要提供历史、存储并启动后台任务。单独调用 `runtime.ask()` 只使用本次传入的上下文。[选择会话与摘要方式](https://github.com/Llugaes/agent-studio-kit/blob/main/docs/context.md)

## 更多示例与开发

在源码仓库根目录执行以下命令。两个示例都使用本地模型替身和临时 SQLite 文件。

```sh
python -m pip install .
python examples/first_agent.py
python examples/segmented_history.py
python -I -m unittest discover -s tests -p "*_test.py"
```

- [大结果按字段补读](https://github.com/Llugaes/agent-studio-kit/blob/main/examples/first_agent.py) 演示从 24 件商品中读出第 8 件的数量，包含一次 `read_fields` 调用。
- [已有历史的异步压缩](https://github.com/Llugaes/agent-studio-kit/blob/main/examples/segmented_history.py) 演示 19 轮和 31 轮时如何复用摘要、展开原文，并验证前台可以在后台压缩期间继续回答。

发布者在 `src/agent_runtime/__init__.py` 更新版本，同步安装示例，在核对过的提交上推送对应的 `vX.Y.Z` 标签。GitHub Actions 从源码包构建 wheel，安装后运行测试和示例，再通过 PyPI Trusted Publishing 发布同一批制品。[发布工作流](https://github.com/Llugaes/agent-studio-kit/blob/main/.github/workflows/publish.yml) · [MIT 许可证](https://github.com/Llugaes/agent-studio-kit/blob/main/LICENSE)
