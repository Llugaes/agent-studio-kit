"""Replays regression cases through the public SDK using a local provider and SQLite."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path

from agent_runtime import (
    ContextOptions,
    Definition,
    HistoryOptions,
    ModelOptions,
    Project,
    RuntimeLimits,
    SQLStore,
    ToolLimit,
    ToolOptions,
    adaptive_preview,
    agentic,
    finish_on_no_progress,
    reserve_final_answer,
    reuse_stable_reads,
    segmented_history,
    shorten_answers,
)
from agent_runtime.providers import Problem


def response(text=None, tool=None, **args):
    message = {"role": "assistant", "content": text}
    if tool:
        message["tool_calls"] = [
            dict(
                id="id-" + tool,
                type="function",
                function=dict(name=tool, arguments=json.dumps(args)),
            )
        ]
    return dict(
        id="reply",
        object="chat.completion",
        created=1,
        model="offline",
        choices=[
            dict(
                index=0, message=message, finish_reason="tool_calls" if tool else "stop"
            )
        ],
    )


def setup(send, *, tools=(), policies=None, max_calls=8, max_tools=7, **project_args):
    project = Project("offline", **project_args)
    project.register_provider("chat", "stub", send)
    for fn, access in tools:
        project.register_tool(
            fn.__name__, fn.__name__, "测试", fn, access=access, stable=access == "read"
        )
    definition = Definition(
        name="测试",
        purpose="测试",
        model="chat",
        maxCalls=max_calls,
        maxTools=max_tools,
        blocks=[dict(id="rule", title="测试", text="查询")],
        abilities=[project.catalog()[fn.__name__] for fn, _ in tools],
        policies=policies or {},
    )
    return project, definition


def latest(body):
    return json.loads(
        next(m["content"] for m in reversed(body["messages"]) if m["role"] == "tool")
    )


class Integration(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = SQLStore(Path(folder.name) / "data.sqlite")
        self.store.install()

    async def test_tight_receipts(self):
        async def run_case(calls, tools, limit, sends):
            seen = []
            queries = []

            async def lookup() -> dict:
                queries.append(1)
                return {
                    "items": [
                        {"quantity": n + 20, "description": "x" * 400}
                        for n in range(24)
                    ]
                }

            async def send(body):
                seen.append(body)
                if len(seen) == 1:
                    return response(tool="lookup")
                data = latest(body)
                path = "/items/7/quantity"
                if data.get("partial"):
                    return response(
                        tool="read_fields", receipt=data["receipt"], paths=[path]
                    )
                if "items" in data:
                    return response(str(data["items"][7]["quantity"]))
                return response(str(data["fields"][path]))

            p, d = setup(
                send,
                tools=[(lookup, "read")],
                max_calls=calls,
                max_tools=tools,
                policies={"receipts": {"id": "adaptive"}},
            )
            sessions = p.runtime(d).sessions(
                self.store, namespace=str((calls, tools)), input_limit=limit
            )
            result = await sessions.ask("s", "r", "第八件数量")
            self.assertEqual(
                (result.get("answer"), len(seen), len(queries)),
                ("27", sends, 1),
                result,
            )
            if sends == 2:
                self.assertEqual("x" * 400 in str(seen[1]), limit is None)

        for case in [
            (3, 2, 1800, 3),
            (3, 1, 1800, 2),
            (2, 2, 1800, 2),
            (2, 1, None, 2),
        ]:
            await run_case(*case)

    async def test_approval_and_fields(self):
        async def run_case(adaptive, options=None):
            seen, queries, writes = [], [], []

            async def lookup() -> dict:
                queries.append(1)
                return {"items": [{"id": n, "body": "x" * 400} for n in range(24)]}

            async def confirm() -> str:
                writes.append(1)
                return "done"

            async def send(body):
                seen.append(body)
                if len(seen) == 1:
                    return response(tool="lookup")
                if len(seen) == 2 and adaptive:
                    return response(
                        tool="read_fields",
                        receipt=latest(body)["receipt"],
                        paths=["/items/7/id"],
                    )
                if len(seen) == 2 + int(adaptive):
                    if adaptive:
                        self.assertEqual(latest(body)["fields"]["/items/7/id"], 7)
                    return response(tool="confirm")
                return response("done")

            p, d = setup(
                send,
                tools=[(lookup, "read"), (confirm, "approve")],
                policies={"receipts": {"id": "adaptive"}} if adaptive else {},
            )
            sessions = p.runtime(d, options=options).sessions(
                self.store, namespace=str((adaptive, bool(options)))
            )
            pending = await sessions.ask("s", "r", "submit")
            self.assertEqual((pending["status"], len(writes)), ("pending", 0), pending)
            result = await sessions.decide(
                "s", "r", pending["action"], approve=True, actor="owner"
            )
            self.assertEqual(
                (result["status"], len(queries), len(writes), len(seen)),
                ("allow", 1, 1, 3 + int(adaptive)),
                result,
            )
            self.assertEqual(await sessions.ask("s", "r", "submit"), result)

        await run_case(False)
        await run_case(True)
        await run_case(True, agentic())

    async def test_backlog_and_manual(self):
        batches = []
        for delay in (10, 11, 18):
            batches.clear()

            async def send(body):
                if body.get("max_tokens") == 540:
                    data = json.loads(body["messages"][-1]["content"])
                    batches.append([row["seq"] for row in data["turns"]])
                    return response("summary")
                return response("内容" * 40)

            p, d = setup(send)
            sessions = p.runtime(d).sessions(self.store, namespace=str(delay))
            for i in range(delay):
                await sessions.ask("s", str(i), "问题")
            while await sessions.compress("s"):
                pass
            covered = [n for group in batches for n in group]
            self.assertEqual(covered, list(range(1, covered[-1] + 1)))
            self.assertGreaterEqual(covered[-1], delay - 5)
            self.assertEqual(batches[0], [1, 2, 3, 4])
        p, d = setup(send, policies={"compression": {"id": "manual"}})
        sessions = p.runtime(d).sessions(self.store, namespace="manual")
        for i in range(7):
            await sessions.ask("s", str(i), "问题")
        self.assertFalse((await sessions.compression_status("s"))["pending"])
        self.assertTrue(await sessions.compress("s"))
        self.assertEqual(batches[-1], list(range(1, 6)))

    async def test_deadlines_and_unknown_write(self):
        async def slow(body):
            await asyncio.sleep(0.2)
            return response("late")

        p, d = setup(
            slow,
            defaults=agentic(model=ModelOptions(timeout_s=1)),
            limits=RuntimeLimits(model_timeout_s=0.03),
        )
        rt = p.runtime(d, options=agentic(model=ModelOptions(retries=1)))
        self.assertEqual(rt.explain()["sources"]["model.timeout_s"], "host")
        result = await rt.ask("q")
        self.assertEqual(
            (result["error"], result["runtime"]["model_requests"]), ("model_timeout", 2)
        )
        result = await p.runtime(d, options=agentic(turn_timeout_s=0.01)).ask("q")
        self.assertEqual(result["error"], "turn_timeout")
        writes = []

        async def save() -> str:
            writes.append(1)
            await asyncio.sleep(0.2)
            return "late"

        for access in ("read", "allow"):
            p, d = setup(lambda body: response(tool="save"), tools=[(save, access)])
            options = agentic(
                tools=ToolOptions(by_name={"save": ToolLimit(timeout_s=0.02)})
            )
            rt = p.runtime(d, options=options)
            if access == "read":
                self.assertEqual((await rt.ask("read"))["error"], "tool_timeout")
            else:
                sessions = rt.sessions(self.store, namespace="writes")
                self.assertEqual(
                    (await sessions.ask("s", "r", "write"))["status"], "unknown"
                )
                self.assertEqual((await sessions.resume("s", "r"))["status"], "unknown")
        self.assertEqual(len(writes), 2)

    async def test_rules_and_steps(self):
        queries, sends, hooks = [], [], []

        async def lookup() -> dict:
            queries.append(1)
            return {"quantity": 27, "body": "x" * 2000}

        async def send(body):
            sends.append(body)
            self.assertEqual(
                (body["temperature"], body["max_completion_tokens"]), (0.2, 850)
            )
            if len(sends) <= 2:
                return response(tool="lookup")
            return response("27")

        def project(value, ctx, default):
            hooks.append(ctx.tool)
            return default(value, extra_keep_fields=["quantity"])

        p, d = setup(
            send,
            tools=[(lookup, "read")],
            policies={"tools": {"id": "repeat", "params": {"limit": 2}}},
        )
        p.register_context_step("stock", stage="receipt", fn=project)
        opts = agentic(
            model=ModelOptions(temperature=0.2, max_output_tokens=850),
            tools=ToolOptions(
                business_calls=2,
                helper_calls=1,
                by_name={"lookup": ToolLimit(max_calls=2)},
                rules=[
                    reuse_stable_reads(),
                    finish_on_no_progress(),
                    reserve_final_answer(),
                ],
            ),
            context=ContextOptions(receipts=adaptive_preview()),
        ).with_step("receipt", wrap="stock")
        rt = p.runtime(d, options=opts)
        result = await rt.ask("q")
        self.assertEqual(
            (len(queries), result.get("answer")), (1, "27"), result.get("error")
        )
        self.assertEqual(hooks[0], "lookup")
        self.assertEqual(latest(sends[1])["preview"]["quantity"], 27)
        self.assertNotIn(
            "lookup", [t["function"]["name"] for t in sends[-1].get("tools", [])]
        )
        self.assertEqual(result["runtime"]["business"], 2)
        self.assertEqual(p.runtime(rt.definition.model_dump()).revision, rt.revision)
        with self.assertRaisesRegex(Problem, "生命周期"):
            setup(send)[0].runtime(d, options=opts)

    async def test_segments_and_stale_results(self):
        started, release = asyncio.Event(), asyncio.Event()
        requests = []

        async def summarize(body):
            block = json.loads(body["messages"][-1]["content"])
            requests.append(block)
            started.set()
            await release.wait()
            return response(
                json.dumps({str(i): "short-" + str(i) for i, _, _ in block})
            )

        p, d = setup(lambda body: response("test"))
        p.register_provider("short", "summary-model", summarize)
        opts = agentic(
            context=ContextOptions(
                history=segmented_history(compress=shorten_answers(model="short"))
            )
        )
        rt = p.runtime(d, options=opts)
        sessions = rt.sessions(self.store, namespace="A", scope="team-a")
        rows = [
            dict(seq=i, user=f"q{i}", answer="answer" * 50, past_only=[{"quantity": i}])
            for i in range(1, 20)
        ]
        first = await sessions.prepare_history("s", rows)
        task = asyncio.create_task(sessions.compress("s", external=True))
        await asyncio.wait_for(started.wait(), 3)
        try:
            self.assertEqual(first, await sessions.prepare_history("s", rows))
            self.assertFalse(await sessions.compress("s", external=True))
            rows[7]["answer"] = "corrected" * 50
            await sessions.prepare_history("s", rows)
        finally:
            release.set()
        self.assertFalse(await task)
        self.assertTrue(await sessions.compress("s", external=True))
        note = json.loads(await sessions.prepare_history("s", rows, reference=8))
        self.assertEqual(note["referenced"]["answer"], rows[7]["answer"])
        self.assertEqual(
            note["history"][7],
            dict(
                seq=8, user="q8", answer_summary="short-8", past_only=[{"quantity": 8}]
            ),
        )
        self.assertEqual(
            [r["seq"] for r in note["history"] if "answer" in r],
            [1, 14, 15, 16, 17, 18, 19],
        )
        self.assertEqual([row[0] for row in requests[-1]], list(range(2, 14)))
        self.assertNotIn(
            "referenced", json.loads(await sessions.prepare_history("s", rows))
        )
        self.assertFalse(await sessions.compress("s", external=True))
        other = rt.sessions(self.store, namespace="A", scope="team-b")
        self.assertNotIn("answer_summary", await other.prepare_history("s", rows))
        self.assertEqual(len(requests), 2)

    async def test_worker_reaches_past_backoff_and_unknown_thread(self):
        def occupy(state, old):
            state["job"] = {"until": time.time() + 300, "revision": "s"}
            return None, None

        for n in range(16):
            await self.store.edit("queue." + str(n), None, occupy)

        def ready(state, old):
            state["job"] = {"until": 0, "revision": "s"}
            return None, None

        await self.store.edit("queue.next", None, ready)
        self.assertEqual(
            await self.store.pending_ready("queue.", "s", time.time()), ["queue.next"]
        )

        writes = []

        def save() -> str:
            time.sleep(0.08)
            writes.append("written")
            return "done"

        p, d = setup(lambda body: response(tool="save"), tools=[(save, "allow")])
        rt = p.runtime(d, options=agentic(tools=ToolOptions(timeout_s=0.015)))
        sessions = rt.sessions(self.store, namespace="thread")
        self.assertEqual((await sessions.ask("s", "r", "save"))["status"], "unknown")
        await asyncio.sleep(0.15)
        self.assertEqual((await sessions.resume("s", "r"))["status"], "unknown")
        self.assertEqual(writes, ["written"])

    async def test_off_fences_late_summary(self):
        started, release = asyncio.Event(), asyncio.Event()
        batches = []

        async def send(body):
            if body.get("max_tokens") == 540:
                source = json.loads(body["messages"][-1]["content"])
                batches.append([row["seq"] for row in source["turns"]])
                started.set()
                await release.wait()
                return response("obsolete summary")
            self.assertNotIn("obsolete summary", str(body))
            return response("example" * 30)

        project, agent = setup(send)
        on = project.runtime(agent, options=agentic()).sessions(
            self.store, namespace="toggle"
        )
        for n in range(6):
            await on.ask("s", str(n), "q")
        job = asyncio.create_task(on.compress("s"))
        await asyncio.wait_for(started.wait(), 3)
        try:
            disabled = agentic(
                context=ContextOptions(history=HistoryOptions(mode="off"))
            )
            off = project.runtime(agent, options=disabled).sessions(
                self.store, namespace="toggle"
            )
            await off.ask("s", "off", "q")
            self.assertFalse(await off.compress("s"))
            self.assertFalse((await off.compression_status("s"))["pending"])
        finally:
            release.set()
        self.assertFalse(await job)
        for n in range(3):
            await on.ask("s", "new" + str(n), "q")
        self.assertTrue(await on.compress("s"))
        self.assertEqual(batches, [[1, 2, 3, 4], [8]])

    async def test_defaults_hooks_and_zero(self):
        calls = []

        async def lookup() -> str:
            self.fail("disabled tool")

        def send(body):
            calls.append(body)
            return response("ok")

        p, d = setup(
            send,
            tools=[(lookup, "read")],
            defaults=agentic(model=ModelOptions(timeout_s=9)),
        )
        self.assertNotIn("options", d.model_dump())
        p.register_context_step(
            "stop_now", stage="stop", fn=lambda counts, ctx, default: True
        )
        for opts in (
            agentic(tools=ToolOptions(business_calls=0)),
            agentic().with_step("stop", wrap="stop_now"),
        ):
            runtime = p.runtime(d, options=opts)
            self.assertEqual(runtime.explain()["options"]["model"]["timeout_s"], 9)
            self.assertEqual((await runtime.ask("q"))["answer"], "ok")
            self.assertFalse(calls[-1].get("tools"))
        self.assertEqual(len(calls), 2)

    async def test_cold_cache_and_retry(self):
        p, d = setup(lambda body: response("ok"))
        batches = []

        async def summarize(source, ctx, default):
            batches.append([row[0] for row in source])
            if len(batches) == 1:
                return {}
            return {str(seq): "short" for seq, _, _ in source}

        p.register_context_step("brief", stage="compress", fn=summarize)
        policy = segmented_history(compress=shorten_answers(retry_s=0.02))
        opts = agentic(context=ContextOptions(history=policy)).with_step(
            "compress", wrap="brief"
        )
        session = p.runtime(d, options=opts).sessions(self.store, namespace="cold")
        rows = [
            {"seq": i, "user": "q", "answer": "original" * 20} for i in range(1, 32)
        ]
        note = await session.prepare_history("s", rows)
        self.assertFalse(await session.compress("s", external=True))
        self.assertEqual(note, await session.prepare_history("s", rows))
        await asyncio.sleep(0.04)
        self.assertTrue(await session.compress("s", external=True))
        self.assertTrue(await session.compress("s", external=True))
        self.assertEqual(
            batches, [list(range(2, 14)), list(range(2, 14)), list(range(14, 26))]
        )
        status = await session.compression_status("s", external=True)
        self.assertEqual(
            (status["blocks"], status["through"], status["pending"]), (2, 25, False)
        )

    async def test_segment_worker(self):
        requests = []

        async def send(body):
            requests.append(body)
            return response("answer" * 30)

        p, d = setup(send)
        p.register_provider(
            "summary", "mock", lambda body: response('{"2":"s2","3":"s3"}')
        )
        history = segmented_history(
            keep_recent=1, block_size=2, compress=shorten_answers(model="summary")
        )
        rt = p.runtime(d, options=agentic(context=ContextOptions(history=history)))
        sessions = rt.sessions(self.store, namespace="worker")
        worker = asyncio.create_task(sessions.worker(0.02))
        try:
            for i in range(4):
                self.assertEqual(
                    (await sessions.ask("s", str(i), "hello"))["status"], "allow"
                )
            async with asyncio.timeout(5):
                while (await sessions.compression_status("s"))["pending"]:
                    await asyncio.sleep(0.02)
            await sessions.ask("s", "next", "q", reference=2)
            payload = json.loads(requests[-1]["messages"][1]["content"])
            self.assertEqual(payload["history"][1]["answer_summary"], "s2")
            self.assertEqual(payload["referenced"]["answer"], "answer" * 30)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
