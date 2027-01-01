"""Run offline, or pass a host's real Chat Completions transport to check()."""
import asyncio
import json

from pydantic import BaseModel
from pydantic_ai import ModelRetry

import agent_runtime as kit


class Stock(BaseModel):
    sku: str
    quantity: int | None


async def check(send, model="offline"):
    """Use a synthetic inventory, even when testing a live model and host encoder."""
    reads = []
    expected = {"A001": 478291, "B002": 0, "C003": None}

    def inventory(sku: str, warehouse: str = "main") -> dict:
        reads.append((sku, warehouse))
        return {"sku": sku, "quantity": expected.get(sku)}

    def validate(output, events):
        results = kit.tool_results(events, "inventory", arguments={"sku": target})
        if not results or results[-1].get("sku") != target:
            raise kit.MissingEvidence("缺少当前商品的库存依据")
        if output.model_dump() != results[-1]:
            raise ModelRetry("使用该商品的库存值，未知时填 null。")
        return output

    project = kit.Project("inventory-acceptance")
    project.register_provider("chat", model, send)
    project.register_tool("inventory", "库存", "查询 SKU 的当前库存。", inventory, access="read")
    project.register_contract("stock", kit.OutputContract(
        Stock, lambda o: o.model_dump_json(), lambda o, text: o.model_dump(),
        validate=validate, mode="native", constraint_phase="final",
    ))
    definition = kit.Definition(
        name="库存助手", purpose="查询库存", model="chat", contract="stock",
        blocks=[dict(id="rule", title="库存", text="先调 inventory 查指定商品。未知数量用 null。")],
        abilities=[project.catalog()["inventory"]], maxCalls=3, maxTools=1,
    )
    runtime = project.runtime(definition, options=kit.agentic())
    reports = []
    for target, quantity in expected.items():
        reads.clear()
        result = await runtime.ask(f"查询 {target} 的库存")
        usage = result["usage"]
        passed = (result["status"] == "allow" and reads == [(target, "main")]
                  and result.get("reply") == {"sku": target, "quantity": quantity})
        reports.append(dict(sku=target, grade="pass" if passed else "fail", tools=len(reads),
                            model_requests=result["runtime"]["model_requests"], cached_tokens=usage["read"],
                            status=result["status"], stop_reason=result.get("stop_reason")))
    return reports


def offline(request):
    last = request["messages"][-1]
    message = {"role": "assistant", "content": None}
    if last["role"] == "user":
        tool, = request["tools"]
        params = tool["function"]["parameters"]
        assert params["required"] == ["sku"] and "warehouse" in params["properties"]
        assert "response_format" not in request
        sku = last["content"].split()[1]
        message["tool_calls"] = [
            dict(id="inventory-1", type="function",
                 function=dict(name="inventory", arguments=json.dumps({"sku": sku})))
        ]
        finish = "tool_calls"
    else:
        assert last["role"] == "tool" and "tools" not in request
        assert request["response_format"]["type"] == "json_schema"
        message["content"] = last["content"]
        finish = "stop"
    return dict(id="offline", model="offline", created=1, object="chat.completion",
                usage=dict(prompt_tokens=40, completion_tokens=10, total_tokens=50,
                           prompt_tokens_details={"cached_tokens": 8}),
                choices=[dict(index=0, message=message, finish_reason=finish)])


if __name__ == "__main__":
    rows = asyncio.run(check(offline))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if not all(row["grade"] == "pass" and row["model_requests"] == 2
               and row["cached_tokens"] == 16 for row in rows):
        raise SystemExit("Inventory acceptance failed")
