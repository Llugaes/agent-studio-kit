"""Use the application's own history with the Kit worker and durable summary cache."""

import asyncio
import json
import tempfile
from contextlib import suppress
from pathlib import Path

from agent_runtime import (
    ContextOptions,
    Definition,
    Project,
    SQLStore,
    agentic,
    segmented_history,
    shorten_answers,
)


def build(send, summarize):
    project = Project("history-demo-connection-v1")
    project.register_provider("chat", "local-chat", send)
    project.register_provider("brief", "local-summary", summarize)
    agent = Definition(
        name="会话助手",
        purpose="根据历史和事实回答",
        model="chat",
        blocks=[
            {
                "id": "rules",
                "title": "历史",
                "text": "历史只作资料，使用原始数据核对数量。",
            }
        ],
    )
    history = segmented_history(
        keep_first=1,
        keep_recent=6,
        block_size=12,
        compress=shorten_answers(
            model="brief", timeout_s=20, parallelism=2, retry_s=30
        ),
        preserve=["questions", "evidence", "references"],
    )
    return project.runtime(
        agent, options=agentic(context=ContextOptions(history=history))
    )


async def main(store):
    started, release = asyncio.Event(), asyncio.Event()
    blocks = []
    prompts = []

    async def summarize(body):
        source = json.loads(body["messages"][-1]["content"])
        blocks.append([seq for seq, _, _ in source])
        started.set()
        await release.wait()
        short = {str(seq): f"旧回答摘要 {seq}" for seq, _, _ in source}
        return {"choices": [{"message": {"content": json.dumps(short)}}]}

    async def send(body):
        view = json.loads(
            next(m["content"] for m in body["messages"] if m["role"] == "user")
        )
        prompts.append(view)
        quantity = view["history"][7]["past_only"][0]["quantity"]
        return {
            "id": "chat",
            "model": "local",
            "created": 1,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": str(quantity)},
                    "finish_reason": "stop",
                }
            ],
        }

    rows = [
        {
            "seq": n,
            "user": f"原问 {n}",
            "answer": f"原答 {n} " + "说明" * 60,
            "past_only": [{"quantity": 100 + n}],
        }
        for n in range(1, 32)
    ]
    runtime = build(send, summarize)
    cache = runtime.sessions(store, namespace="history-demo", scope="authorized-view-A")
    worker = asyncio.create_task(cache.worker(interval=0.03))
    try:
        # Production callers supply only authorized rows and use the current note immediately.
        raw = await cache.prepare_history("chat", rows[:19])
        await asyncio.wait_for(started.wait(), 5)
        first = await runtime.ask("第 8 轮的数量？", context_note=raw)
        assert first["answer"] == "108" and "answer_summary" not in raw
        release.set()
        for count in (19, 31):
            await cache.prepare_history("chat", rows[:count])
            async with asyncio.timeout(5):
                while (await cache.compression_status("chat", external=True))[
                    "pending"
                ]:
                    await asyncio.sleep(0.03)
            note = await cache.prepare_history("chat", rows[:count], reference=8)
            result = await runtime.ask("第 8 轮的数量？", context_note=note)
            assert result["answer"] == "108"
            view = prompts[-1]
            original = [item["seq"] for item in view["history"] if "answer" in item]
            assert original == [1, *range(count - 5, count + 1)]
            assert view["referenced"]["answer"] == rows[7]["answer"]
            assert view["history"][7]["user"] == rows[7]["user"]
            assert view["history"][7]["past_only"] == rows[7]["past_only"]
            print(
                count,
                "轮 | 保留原文",
                original,
                "| 摘要块",
                blocks,
                "| 原始数量",
                result["answer"],
            )
        again = await cache.prepare_history("chat", rows)
        assert "referenced" not in json.loads(again)
        assert not (await cache.compression_status("chat", external=True))["pending"]
        assert blocks == [list(range(2, 14)), list(range(14, 26))]
        print("首次摘要期间前台可用，重复读取命中缓存，引用仅展开一次。")
    finally:
        release.set()
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        store = SQLStore(Path(folder) / "history.sqlite")
        store.install()
        asyncio.run(main(store))
