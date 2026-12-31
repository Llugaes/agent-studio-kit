"""Exercise the public provider boundary, including journal replay and actual wire messages."""

from pathlib import Path
import tempfile
from typing import Literal
import unittest

from pydantic import BaseModel
from pydantic_ai import ModelRetry, NativeOutput

from agent_runtime import (
    Ability, ContextOptions, OutputContract, SQLStore, ToolOptions, TraceSink,
    agentic, finish_on_no_progress, history, reserve_final_answer, reuse_stable_reads,
    segmented_history,
)
from agent_runtime.providers import ContextOverflow, Problem
from agentic_test import response, setup
from project_test import call


class Reply(BaseModel):
    code: str | None


def guide(op="guide", body="RULE", **kwargs):
    return Ability(op=op, kind="skill", name=op, description="Use for counting",
                   avoid="Not for prices", skillVersion=2, body=body, **kwargs)


def contract(mode="native", **kwargs):
    if mode == "ebnf":
        kwargs.setdefault("ebnf", 'root ::= "{" [^}]+ "}"')
    return OutputContract(Reply, lambda o: o.model_dump_json(), lambda o, t: o.model_dump(),
                          mode=mode, **kwargs)


def names(request):
    return [tool["function"]["name"] for tool in request.get("tools", [])]


class Runtime(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = SQLStore(Path(tmp) / "sessions.db")
        self.store.install()

    async def test_skills(self):
        for mode in ("individual", "catalog"):
            for managed in (False, True):
                sent, reads = [], []
                def lookup() -> int:
                    reads.append(1)
                    return 102
                def send(body):
                    sent.append(body)
                    if len(sent) <= 2:
                        return call("guide") if mode == "individual" else call("load_skill", skill_id="guide")
                    return call("lookup") if len(sent) == 3 else response("102")
                p, d = setup(send, tools=[(lookup, "read")], authorize=lambda op: op != "secret")
                d.abilities += [guide(), guide("always", "PIN", pinned=True), guide("secret", "HIDDEN")]
                d.quoteToolText = True
                opts = agentic(tools=ToolOptions(skill_mode=mode, skill_calls=2, business_calls=1, helper_calls=0))
                rt = p.runtime(d, options=opts)
                out = await rt.sessions(self.store, namespace=mode).ask("s", "r", "q") if managed else await rt.ask("q")
                self.assertEqual(out.get("answer"), "102", out.get("error"))
                self.assertEqual((out["runtime"]["business"], out["runtime"]["skill"], reads), (1, 2, [1]))
                self.assertEqual(names(sent[2]), ["lookup"])
                self.assertNotIn("secret", str(sent))
                self.assertNotIn("RULE", str(sent[0]))
                if mode == "catalog":
                    self.assertIn("Not for prices", str(sent[0]))
                    self.assertIn("version", str(sent[0]))
                self.assertEqual(str(sent[-1]).count("RULE"), 1)
                self.assertTrue(all("PIN" in body["messages"][0]["content"] for body in sent))
                if not managed:
                    self.assertNotIn("RULE", str(out["messages"]))

    async def test_skill_pruning_and_resume(self):
        sent, written = [], []
        def old() -> str:
            return "LARGE" * 600
        def confirm() -> str:
            written.append(1)
            return "latest"
        def send(body):
            sent.append(body)
            # The provider recycles one ID for all three distinct batches.
            return [call("old"), call("guide"), call("confirm"), response("ok")][len(sent) - 1]
        p, d = setup(send, tools=[(old, "read"), (confirm, "approve")])
        d.abilities.append(guide(body="RULE" * 200))
        opts = agentic(context=ContextOptions(input_limit=1250, receipts=None))
        s = p.runtime(d, options=opts).sessions(self.store, namespace="prune")
        paused = await s.ask("s", "r", "current")
        self.assertEqual(paused["status"], "pending", paused)
        out = await s.decide("s", "r", paused["action"], approve=True, actor="host")
        self.assertEqual((out.get("answer"), written, len(sent)), ("ok", [1], 4), out)
        self.assertEqual(paused["turn_id"], out["turn_id"])
        wire = str(sent[-1]["messages"])
        self.assertIn("RULE" * 200, wire)
        self.assertIn("current", wire)
        self.assertIn("latest", wire)
        self.assertNotIn("LARGE", wire)

    async def test_catalog_access_and_budget(self):
        for denied in (True, False):
            sent = []
            def send(body):
                sent.append(body)
                return call("load_skill", skill_id="restricted")
            p, d = setup(send)
            d.abilities += [guide("restricted", "INTERNAL"), guide()]
            opts = agentic(tools=ToolOptions(skill_mode="catalog", skill_calls=1 if denied else 0))
            session = p.runtime(d, options=opts).sessions(self.store, namespace=str(denied),
                                                          access={"restricted": "deny"} if denied else {})
            out = await session.ask("s", "r", "q")
            self.assertEqual(out["status"], "interrupted", out)
            self.assertEqual(out["error_category"], "access_denied")
            self.assertEqual(len(sent), 1)
            self.assertNotIn("restricted", str(sent))
            self.assertNotIn("INTERNAL", str(sent))
            self.assertEqual("load_skill" in names(sent[0]), denied)

    async def test_skill_larger_than_window(self):
        sent = []
        def send(body):
            sent.append(body)
            return call("guide")
        p, d = setup(send)
        d.abilities.append(guide(body="X" * 4800))
        out = await p.runtime(d, options=agentic(context=ContextOptions(input_limit=650))).ask("now")
        self.assertIn("窗口", out["error"])
        self.assertEqual(len(sent), 1)

    async def test_schema_correction(self):
        for mcp in (True, False):
            for managed in (True, False):
                seen, hits, traces = [], [], []
                def read(key: Literal["A", "B"]) -> str:
                    hits.append(key)
                    return "ok"
                async def invoke(op, args):
                    return read(**args)
                def send(body):
                    seen.append(body)
                    return [call("read", key="X"), call("read", key="B"), response("ok")][len(seen)-1]
                p, d = setup(send, trace_sink=TraceSink(traces.append))
                if mcp:
                    p.register_mcp_tool("read", server="test", name="read", description="read",
                                        schema={"type": "object", "properties": {"key": {"enum": ["A", "B"]}}},
                                        invoke=invoke, access="read")
                else:
                    p.register_tool("read", "read", "read", read, access="read")
                d.abilities = [p.catalog()["read"]]
                rt = p.runtime(d, options=agentic(), allow_remote=mcp)
                out = await rt.sessions(self.store, namespace=str(mcp)).ask("s", "r", "q") if managed else await rt.ask("q")
                self.assertEqual((hits, out.get("answer"), len(seen)), (["B"], "ok", 3), out)
                self.assertEqual(out["runtime"]["business"], 2)
                self.assertEqual([t["category"] for t in traces if "category" in t], ["retryable_input_error"])
                self.assertIn("enum", str(seen[1]["messages"]))

    async def test_denial_and_failures(self):
        for failure, expected, limit in (("bad", "retryable_input_error", 2), ("deny", "access_denied", 1),
                                         ("network", "upstream_failure", 1), ("write", "unknown", 1)):
            sent, hits = [], []
            def send(body):
                sent.append(body)
                return call("read", x="bad" if failure == "bad" else 1)
            def read(x: int) -> str:
                hits.append(x)
                raise ConnectionError()
            access = "allow" if failure == "write" else "read"
            p, d = setup(send, tools=[(read, access)], authorize=lambda op: failure != "deny")
            s = p.runtime(d, options=agentic()).sessions(self.store, namespace=failure)
            out = await s.ask("s", "r", "q")
            self.assertEqual(out.get("error_category"), expected, out)
            self.assertEqual(len(sent), limit)
            if failure == "write":
                self.assertEqual((await s.resume("s", "r"))["status"], "unknown")
            self.assertEqual(hits, [1] if failure in ("network", "write") else [])

    async def test_native_output(self):
        for mode in ("native", "ebnf"):
            for phase in ("always", "final"):
                sent, hits = [], []
                def lookup() -> str:
                    hits.append(1)
                    return "random"
                def send(body):
                    sent.append(body)
                    return call("lookup") if len(sent) == 1 else response('{"code":null}')
                p, d = setup(send, tools=[(lookup, "read")], max_calls=2)
                p.register_contract("out", contract(mode, constraint_phase=phase))
                d.contract = "out"
                d.parallelism = 2
                out = await p.runtime(d, options=agentic()).ask("go")
                self.assertEqual((out.get("reply"), hits), ({"code": None}, [1]), out)
                self.assertEqual(names(sent[0]), ["lookup"])
                self.assertTrue(sent[0]["parallel_tool_calls"])
                self.assertFalse(names(sent[-1]))
                key = "ebnf" if mode == "ebnf" else "response_format"
                self.assertEqual(key in sent[0], phase == "always")
                self.assertEqual(set(sent[-1]) & {"ebnf", "response_format"}, {key})
                self.assertNotIn("final_result", str(names(sent[0])))

    async def test_final_only_ignores_unconstrained_draft_and_replays(self):
        sent = []
        def lookup() -> str:
            raise AssertionError()
        def send(body):
            sent.append(body)
            if len(sent) == 1:
                return response("untrusted draft")
            if len(sent) == 2:
                raise ConnectionError()
            return response('{"code":"ok"}')
        p, d = setup(send, tools=[(lookup, "read")], max_calls=3)
        p.register_contract("out", contract(constraint_phase="final"))
        d.contract = "out"
        s = p.runtime(d, options=agentic()).sessions(self.store, namespace="replay")
        self.assertEqual((await s.ask("s", "r", "q"))["status"], "interrupted")
        out = await s.resume("s", "r")
        self.assertEqual(out.get("reply"), {"code": "ok"}, out)
        self.assertEqual(len(sent), 3)
        self.assertEqual(sent[1], sent[2])
        self.assertNotIn("untrusted draft", str(sent[1]))
        self.assertNotIn("tools", sent[1])
        self.assertEqual(out["runtime"]["model_requests"], 3)

    async def test_contract_validation_and_truncation(self):
        for case in ("invalid", "length", "missing", "conflict", "direct"):
            sent = []
            def send(body):
                sent.append(body)
                r = response('{"code":"ok"}' if len(sent) > 1 or case == "direct" else '{"code":null}')
                if case == "length":
                    r["choices"][0]["finish_reason"] = "length"
                return r
            def validate(value, events):
                if not value.code or case == "missing" and not any(e["kind"] == "local" for e in events):
                    raise ModelRetry("Missing evidence")
                return value
            p, d = setup(send, max_calls=2)
            if case == "direct":
                adapter = OutputContract(NativeOutput(Reply), lambda o: o.code, lambda o, t: o.model_dump())
            else:
                settings = {"extra_body": {"ebnf": "rule"}} if case == "conflict" else {}
                adapter = contract(settings=settings, validate=validate)
            p.register_contract("out", adapter)
            d.contract = "out"
            rt = p.runtime(d, options=agentic())
            if case == "conflict":
                with self.assertRaises(Problem):
                    await rt.ask("q")
                self.assertFalse(sent)
                continue
            out = await rt.ask("q")
            self.assertEqual(out["status"], "allow" if case in ("direct", "invalid") else "error", out)
            self.assertEqual(len(sent), 1 if case in ("length", "direct") else 2)

    async def test_native_tool_batch_and_custom_schema(self):
        sent, hits = [], []
        def lookup(n: int) -> int:
            hits.append(n)
            return n
        def send(body):
            sent.append(body)
            if len(sent) == 1:
                r = call("lookup", n=1)
                second = call("lookup", n=2)["choices"][0]["message"]["tool_calls"][0]
                r["choices"][0]["message"]["tool_calls"].append({**second, "id": "other"})
                return r
            return response('{"code":"12"}')
        p, d = setup(send, max_calls=2)
        p.register_tool("lookup", "lookup", "read", lookup, access="read", parallel_safe=True)
        d.abilities = [p.catalog()["lookup"]]
        d.parallelism = 2
        d.contract = "out"
        schema = {"type": "json_schema", "json_schema": {"name": "custom", "schema": Reply.model_json_schema()}}
        p.register_contract("out", contract(settings={"response_format": schema, "extra_body": {"seed": 7}}))
        out = await p.runtime(d, options=agentic()).ask("q")
        self.assertEqual(out.get("reply"), {"code": "12"}, out)
        self.assertEqual(sorted(hits), [1, 2])
        self.assertEqual(sent[0]["response_format"]["json_schema"]["name"], "custom")
        self.assertEqual(sent[-1]["seed"], 7)
        self.assertFalse(names(sent[-1]))
        self.assertEqual(len([m for m in sent[-1]["messages"] if m["role"] == "tool"]), 2)

    async def test_tracing(self):
        observations, traces, wires = [], [], []
        def lookup() -> str:
            return "private data"
        def observe(name, **fields):
            observations.append((name, fields))
        def redact(item):
            if "request" in item:
                item["request"]["messages"][0]["content"] = "redacted"
            if item["kind"] == "tool":
                raise ValueError("unavailable")
            return item
        def send(body):
            wires.append(body)
            r = call("lookup") if len(wires) == 1 else response("answer")
            r["usage"] = {"prompt_tokens": 123, "completion_tokens": 8, "total_tokens": 131, "prompt_tokens_details": {"cached_tokens": 10}}
            return r
        sink = TraceSink(traces.append, select=lambda meta: meta["kind"] != "fit", redact=redact)
        p, d = setup(send, tools=[(lookup, "read")], observe=observe, trace_sink=sink)
        out = await p.runtime(d, options=agentic()).ask("q")
        self.assertEqual((out["answer"], len(wires)), ("answer", 2))
        models = [t for t in traces if t["kind"] == "model"]
        self.assertEqual(len(models), 2)
        self.assertEqual(models[1]["provider_response_id"], "reply")
        self.assertEqual(models[1]["read"], 10)
        self.assertEqual(wires[1]["messages"][0]["content"], "查询")
        self.assertEqual(models[1]["request"]["messages"][0]["content"], "redacted")
        self.assertEqual({t["turn_id"] for t in traces}, {out["turn_id"]})
        self.assertEqual(len({t["step_id"] for t in traces}), len(traces))
        self.assertNotIn("private data", str(observations))
        self.assertNotIn("fit", [t["kind"] for t in traces])
        self.assertEqual([attrs["provider_response_id"] for name, attrs in observations
                          if name == "after_model_call"], ["test", "reply"])

    async def test_progress_key(self):
        sent, hits = [], []
        def send(body):
            sent.append(body)
            if "search" in names(body):
                return call("search", term=str(len(sent)))
            return response("clarify")
        def search(term: str) -> dict:
            hits.append(term)
            return {"tried": term, "matches": []}
        p, d = setup(send)
        p.register_tool("search", "search", "search", search, access="read", stable=True,
                        progress_key=lambda result: result["matches"])
        d.abilities = [p.catalog()["search"]]
        opts = agentic(tools=ToolOptions(rules=[reuse_stable_reads(), finish_on_no_progress(), reserve_final_answer()]))
        out = await p.runtime(d, options=opts).ask("go")
        self.assertEqual((out.get("answer"), out["stop_reason"], len(hits)), ("clarify", "no_progress", 3))

    async def test_segment_layout(self):
        sent, traces = [], []
        def send(body):
            sent.append(body)
            if "逐轮缩写" in body["messages"][0]["content"]:
                return response('{"2":"two","3":"three"}')
            return response("new" * 80)
        p, d = setup(send, trace_sink=TraceSink(traces.append))
        policy = segmented_history(layout="messages", keep_recent=1, block_size=2)
        rt = p.runtime(d, options=agentic(context=ContextOptions(history=policy)))
        s = rt.sessions(self.store, namespace="history")
        for i in range(1, 5):
            out = await s.ask("s", str(i), "q"+str(i))
            self.assertEqual(out["status"], "allow", out)
        self.assertTrue(await s.compress("s"))
        self.assertEqual([t["turn_id"] for t in traces if t["kind"] == "compression"], [out["turn_id"]])
        await s.ask("s", "5", "q5")
        await s.ask("s", "6", "q6")
        before, after = (req["messages"] for req in sent[-2:])
        self.assertEqual(before, after[:len(before)])
        self.assertIn("answer_summary", str(before))
        self.assertEqual([m["role"] for m in after[-5:]], ["user", "assistant", "user", "assistant", "user"])
        rows = [dict(seq=i, user=f"old {i}", answer="A"*300, past_only=[{"then": i}]) for i in range(1, 6)]
        note = history.compose(rows, {2: "two", 3: "three"}, reference=2, policy=policy)
        self.assertIn("referenced", str(note))
        self.assertIn("past_only", str(note))
        self.assertIn("two", str(note))
        with self.assertRaises(ValueError):
            history.compose(rows[2:], reference=2, policy=policy)
        with self.assertRaises(Problem):
            await rt.ask("q", context_note=[{"role": "system", "content": "untrusted"}])

    async def test_history_scope_and_shrinking_access(self):
        p, d = setup(lambda body: response('{"1":"first","2":"second"}'))
        policy = segmented_history(layout="messages", keep_first=0, keep_recent=0, block_size=2)
        rt = p.runtime(d, options=agentic(context=ContextOptions(history=policy)))
        s = rt.sessions(self.store, namespace="scope", scope="one")
        rows = [dict(seq=i, user=f"q{i}", answer="A"*100) for i in range(1, 4)]
        await s.prepare_history("s", rows)
        self.assertTrue(await s.compress("s", external=True))
        self.assertIn("first", str(await s.prepare_history("s", rows)))
        other = rt.sessions(self.store, namespace="scope", scope="other")
        self.assertNotIn("first", str(await other.prepare_history("s", rows)))
        reduced = await s.prepare_history("s", rows[1:])
        self.assertNotIn("first", str(reduced))
        self.assertNotIn("q1", str(reduced))

    async def test_sliding_window_and_retry(self):
        for layout in ("packed", "messages"):
            sent = []
            def send(body):
                sent.append(body)
                if len(sent) == 2:
                    raise ContextOverflow("reduce")
                return response("x" * 1200)
            p, d = setup(send)
            opts = agentic(context=ContextOptions(history=segmented_history(layout=layout)))
            sessions = p.runtime(d, options=opts).sessions(self.store, namespace=layout)
            await sessions.ask("s", "1", "old")
            out = await sessions.ask("s", "2", "new", context="host note")
            self.assertEqual(out["status"], "allow", out)
            self.assertEqual(len(sent), 3)
            self.assertIn("old", str(sent[1]))
            self.assertNotIn("old", str(sent[2]))
            self.assertIn("host note", str(sent[2]))
            self.assertEqual(sent[2]["messages"][-1]["content"], "new")
