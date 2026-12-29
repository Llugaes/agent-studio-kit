"""Run offline by default. To use your own Chat Completions model, pass --live."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from agent_runtime import (
    ContextOptions,
    Definition,
    ModelOptions,
    Project,
    SQLStore,
    ToolLimit,
    ToolOptions,
    agentic,
    finish_on_no_progress,
    reserve_final_answer,
    reuse_stable_reads,
)


async def inventory() -> dict:
    """A business read. Replace with the authorized inventory client."""
    return {
        "items": [
            {"code": f"sku-{i + 1}", "quantity": 20 + i, "description": "example " * 50}
            for i in range(24)
        ]
    }


def offline_model(body):
    """A deterministic provider for testing the real tool loop without an API key."""
    results = [
        json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"
    ]
    message = {"role": "assistant", "content": None}
    path = "/items/7/quantity"
    if not results:
        name, arguments = "inventory", {}
    elif results[-1].get("partial"):
        name = "read_fields"
        arguments = {"receipt": results[-1]["receipt"], "paths": [path]}
    else:
        data = results[-1]
        count = (
            data["fields"][path] if "fields" in data else data["items"][7]["quantity"]
        )
        message["content"] = f"第 8 件商品的库存为 {count}。"
    if message["content"] is None:
        message["tool_calls"] = [
            {
                "id": f"lookup-{len(results)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
    return {
        "id": f"demo-{len(results)}",
        "model": "local",
        "created": 1,
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
            }
        ],
    }


def build(live=False):
    project = Project("inventory-v1")
    if live:
        project.register_model(
            "chat",
            os.environ["KIT_MODEL_URL"],
            os.environ["KIT_MODEL_NAME"],
            os.environ.get("KIT_MODEL_KEY", ""),
        )
    else:
        project.register_provider("chat", "local", offline_model)
    project.register_tool(
        "inventory",
        "库存清单",
        "读取按顺序排列的商品和库存数量",
        inventory,
        access="read",
        stable=True,
    )
    definition = Definition(
        name="库存助手",
        purpose="查询库存",
        model="chat",
        blocks=[
            {
                "id": "rules",
                "title": "依据",
                "text": "只根据查询结果回答，字段被折叠时按路径补读。",
            }
        ],
        abilities=[project.catalog()["inventory"]],
        maxCalls=5,
        maxTools=4,
    )
    options = agentic(
        turn_timeout_s=90,
        model=ModelOptions(timeout_s=25, max_output_tokens=1200),
        tools=ToolOptions(
            timeout_s=8,
            business_calls=2,
            helper_calls=2,
            by_name={"inventory": ToolLimit(max_calls=2, timeout_s=3)},
            rules=[
                reuse_stable_reads(),
                finish_on_no_progress(),
                reserve_final_answer(),
            ],
        ),
        context=ContextOptions(input_limit=8000),
    )
    return project.runtime(definition, options=options)


async def main(live):
    runtime = build(live)
    print("生效的工具设置", runtime.explain()["tools"])
    with tempfile.TemporaryDirectory() as folder:
        store = SQLStore(Path(folder) / "inventory.db")
        store.install()
        sessions = runtime.sessions(store, namespace="inventory-demo")
        result = await sessions.ask(
            "conversation", "question-1", "第 8 件商品的库存是多少？"
        )
        if result["status"] != "allow":
            raise RuntimeError(result.get("error", result["status"]))
        print(result["answer"])
        usage = result["runtime"]
        print(
            "模型请求",
            usage["model_requests"],
            "业务工具",
            usage["business"],
            "辅助工具",
            usage["helper"],
        )
        if not live:
            assert result["answer"] == "第 8 件商品的库存为 27。"
            assert (usage["model_requests"], usage["business"], usage["helper"]) == (
                3,
                1,
                1,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="使用 KIT_MODEL_URL 和 KIT_MODEL_NAME 指定的模型",
    )
    asyncio.run(main(parser.parse_args().live))
