"""Runtime 2 project isolation, real Pydantic AI execution and session recovery, no network."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from agent_runtime import Definition, OutputContract, Project, SQLStore, operation_key
from pydantic import BaseModel
from pydantic_ai import ModelRetry


class Answer(BaseModel):
    text: str


def definition(p, op="read_value"):
    return Definition(
        name="agent",
        purpose="test",
        model="common",
        contract="output",
        blocks=[{"id": "prompt", "title": "policy", "text": "Use available evidence."}],
        abilities=[p.catalog()[op]] if op else [],
    )


def call(name, **kwargs):
    fn = {"name": name, "arguments": json.dumps(kwargs)}
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"type": "function", "id": "op", "function": fn}],
    }
    return {
        "id": "test",
        "model": "stub",
        "object": "chat.completion",
        "created": 1,
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
    }


def configured(send, *, revision="test", validate=None, **kwargs):
    p = Project(revision, **kwargs)
    p.register_provider("common", revision, send, settings={"temperature": 0.25})
    p.register_contract(
        "output",
        OutputContract(
            Answer,
            lambda v: v.text,
            lambda v, text: {"value": text},
            **({"validate": validate} if validate else {}),
        ),
    )
    return p


class Projects(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent(self):
        barrier = asyncio.Barrier(2)

        async def check(key):
            events = []

            def observe(event, **fields):
                events.append(event)
                if event == "after_tool_call":
                    raise ValueError("telemetry outage")

            async def send(body):
                assert body["model"] == key and body["temperature"] == 0.25
                last = body["messages"][-1]
                await asyncio.wait_for(barrier.wait(), 3)
                if last["role"] == "user":
                    return call("read_value")
                assert last["content"] == key
                return call("final_result", text=last["content"])

            def read_value() -> str:
                return key

            p = configured(send, observe=observe, revision=key)
            p.register_tool("read_value", "read", key, read_value, access="read")
            d = definition(p)
            runtime = p.runtime(d)
            d.blocks[0].text = "changed after load"
            out = await runtime.ask("question")
            self.assertEqual(out["answer"], key, out.get("error"))
            self.assertEqual(out["projectRevision"], key)
            self.assertEqual(
                events,
                [
                    "on_turn_start",
                    "before_model_call",
                    "after_model_call",
                    "before_tool_call",
                    "after_tool_call",
                    "before_model_call",
                    "after_model_call",
                    "on_output_validate",
                    "on_output_ready",
                    "on_turn_end",
                ],
            )

        await asyncio.gather(check("first"), check("second"))
        self.assertNotIn("read_value", Project("blank").catalog())

    async def test_cancel(self):
        started = asyncio.Event()
        events = []

        async def send(body):
            started.set()
            await asyncio.Future()

        p = configured(send, observe=lambda name, **attrs: events.append(name))
        task = asyncio.create_task(p.runtime(definition(p, None)).ask("x"))
        await asyncio.wait_for(started.wait(), 4)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(events[-2:], ["on_cancel", "on_turn_end"])

    async def test_contract_retry(self):
        attempts = []

        def validate(v, events):
            attempts.append(v.text)
            if v.text != "ok":
                raise ModelRetry("invalid reference")
            return v

        p = configured(
            lambda body: call("final_result", text="ok" if attempts else "ref</think>01"),
            validate=validate,
        )
        out = await p.runtime(definition(p, None)).ask("x")
        self.assertEqual(attempts, ["ref</think>01", "ok"])
        self.assertEqual(out["reply"], {"value": "ok"})

    async def test_session(self):
        writes = []

        def save() -> str:
            writes.append(operation_key.get())
            return "done"

        def send(body):
            if body["messages"][-1]["role"] == "user":
                return call("save")
            return call("final_result", text="done")

        p = configured(send)
        p.register_tool("save", "save", "save", save, access="approve")
        runtime = p.runtime(definition(p, "save"))
        with tempfile.TemporaryDirectory() as folder:
            db = SQLStore(Path(folder) / "a.db")
            db.install()
            s = runtime.sessions(db, namespace="demo")
            pending = await s.ask("user", "request", "save")
            self.assertEqual(pending["status"], "pending", pending)
            self.assertFalse(writes)
            result = await s.decide("user", "request", pending["action"], approve=True, actor="reviewer")
            again = await runtime.sessions(db, namespace="demo").ask("user", "request", "save")
            self.assertEqual(result, again)
            self.assertEqual(len(writes), 1)
            self.assertTrue(writes[0])
            self.assertEqual(result["reply"], {"value": "done"})

    async def test_revocation(self):
        allowed = {"lookup"}
        used = []

        async def invoke(op, args):
            used.append(op)
            return "value"

        def send(body):
            allowed.clear()
            return call("lookup")

        p = configured(send, authorize=allowed.__contains__)
        p.register_mcp_tool(
            "lookup",
            server="remote",
            name="lookup",
            description="get",
            schema={"type": "object", "properties": {}},
            invoke=invoke,
            access="read",
        )
        d = definition(p, "lookup")
        with self.assertRaisesRegex(Exception, "外部工具"):
            p.runtime(d)
        out = await p.runtime(d, allow_remote=True).ask("x")
        self.assertEqual(out["status"], "error")
        self.assertIn("denied", out["error"])
        self.assertFalse(used)

    async def test_mcp_session(self):
        from mcp import Client
        from mcp.server.mcpserver import Context, MCPServer
        from mcp.types import RequestParamsMeta

        server = MCPServer("inventory")
        identity = {"actor": "bound"}

        @server.tool(structured_output=True)
        def inventory(ctx: Context) -> dict[str, int]:
            assert ctx.request_context.meta["actor"] == identity["actor"]
            return {"value": 17}

        calls = []
        async with Client(server) as client:
            (tool,) = (await client.list_tools()).tools

            async def invoke(op, args):
                result = await client.call_tool(tool.name, args, meta=RequestParamsMeta(**identity))
                assert not result.is_error
                calls.append(result.structured_content)
                return result.structured_content

            async def send(body):
                assert "actor" not in json.dumps(body)
                if body["messages"][-1]["role"] == "tool":
                    assert json.loads(body["messages"][-1]["content"]) == {"value": 17}
                    return call("final_result", text="17")
                return call("inventory")

            p = configured(send)
            p.register_mcp_tool(
                "inventory",
                server="inventory",
                name=tool.name,
                description="inventory",
                schema=tool.input_schema,
                invoke=invoke,
                access="read",
            )
            runtime = p.runtime(definition(p, "inventory"), allow_remote=True)
            self.assertEqual((await runtime.ask("holdings"))["answer"], "17")
            self.assertEqual(calls, [{"value": 17}])

    async def test_snapshot(self):
        mutable = {"temperature": 0.22}

        def send(body):
            assert body["temperature"] == 0.22
            return call("final_result", text="ok")

        p = Project("r1")
        p.register_provider("common", "stub", send, settings=mutable)
        p.register_contract(
            "output", OutputContract(Answer, lambda v: v.text, lambda v, text: {"message": text})
        )
        mutable["temperature"] = 0.9
        runtime = p.runtime(definition(p, None))
        result = await runtime.ask("test")
        self.assertEqual(result["answer"], "ok", result.get("error"))
        self.assertEqual(result["usage"]["count"], 1)
        with self.assertRaises(ValueError):
            p.register_provider("common", "other", send)
        other = Project("r2")
        self.assertNotIn("inventory", other.catalog())
        with self.assertRaisesRegex(Exception, "输出协议"):
            other.runtime(definition(other, None))

    async def test_same_id_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            store = SQLStore(Path(folder) / "shared.db")
            store.install()

            def session(label):
                p = configured(lambda body: call("final_result", text=label), revision=label)
                return p.runtime(definition(p, None)).sessions(store, namespace=label)

            a, b = session("A"), session("B")
            result = await asyncio.gather(a.ask("player", "r1", "x"), b.ask("player", "r1", "x"))
            self.assertEqual([x["reply"]["value"] for x in result], ["A", "B"])
            self.assertEqual((await session("A").ask("player", "r1", "x")), result[0])

    async def test_model_budget(self):
        events = []

        def send(body):
            return call("read_value")

        p = configured(send, observe=lambda event, **attrs: events.append(event))

        def read_value() -> str:
            return "read"

        p.register_tool("read_value", "read", "read", read_value, access="read")
        d = definition(p)
        d.maxCalls = 2
        run = await p.runtime(d).ask("x")
        self.assertEqual(run["status"], "error")
        self.assertEqual(events.count("before_model_call"), 2)
        self.assertEqual(events[-2:], ["on_error", "on_turn_end"])


if __name__ == "__main__":
    unittest.main()
