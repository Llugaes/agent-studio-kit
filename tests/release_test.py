"""Cross-feature acceptance at the actual provider, tool and session boundaries."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import ModelRetry

import agent_runtime as kit
from agent_runtime.business_sessions import Conflict
from agent_runtime.providers import ContextOverflow
from agentic_test import response, setup
from runtime_test import contract, names


class Stock(BaseModel):
    quantity: int | None


class Release(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = kit.SQLStore(Path(tmp) / "sessions.db")
        self.store.install()

    async def test_skill_and_stable_reads_under_pressure(self):
        for managed in (False, True):
            for quota, limit in ((1, 600), (2, 600), (1, 1200), (2, 1200), (3, 480), (3, 540)):
                with self.subTest(managed=managed, quota=quota, limit=limit):
                    await self.check_window(managed, quota, limit)

    async def check_window(self, managed, quota, limit):
        repeat = quota == 3
        sent, reads = [], []

        def inventory() -> dict:
            reads.append(1)
            return {"quantity": 478291, "description": "d" * (950 if repeat else 680)}

        def provider(request):
            sent.append(request)
            target = "guide" if len(sent) == 1 and not repeat else "inventory"
            if len(sent) <= 2 and target in names(request):
                result = response(tool=target)
                result["choices"][0]["message"]["tool_calls"][0]["id"] = f"call{len(sent)}"
                return result
            return response("finished")

        p, d = setup(provider, max_calls=4, max_tools=3)
        p.register_tool("inventory", "inventory", "查库存", inventory, access="read", stable=True)
        d.abilities = [p.catalog()["inventory"]]
        rules = [kit.reserve_final_answer()]
        if repeat:
            rules.append(kit.reuse_stable_reads())
        else:
            d.abilities.append(kit.Ability(
                op="guide", kind="skill", name="guide", description="get required instructions",
                body="RULE_UNIT " + "x" * 1280, skillVersion=1,
            ))
        runtime = p.runtime(d, options=kit.agentic(
            tools=kit.ToolOptions(business_calls=quota, helper_calls=0, rules=rules),
            context=kit.ContextOptions(input_limit=limit),
        ))
        if managed:
            session = runtime.sessions(self.store, namespace=f"window-{quota}-{limit}")
            result = await session.ask("s", "r", "Q")
        else:
            result = await runtime.ask("Q")
        self.assertEqual((result["status"], len(sent), reads), ("allow", 3, [1]))
        self.assertEqual(result["runtime"]["business"], 2 if repeat else 1)
        self.assertIn("478291", str(sent[-1]["messages"]))
        if not repeat:
            self.assertIn("RULE_UNIT", str(sent[-1]["messages"]))

    async def test_reserved_attempts(self):
        for cause in (None, ConnectionError, TimeoutError, ContextOverflow):
            for maximum in (2, 3):
                with self.subTest(cause=cause, maximum=maximum):
                    sent, writes = [], []

                    def save() -> dict:
                        writes.append(kit.operation_key.get())
                        return {"ok": True}

                    def send(body):
                        if body["messages"][-1].get("content") == "previous":
                            return response("x" * 600)
                        sent.append(body)
                        if cause and len(sent) == 1:
                            raise cause()
                        if "save" in names(body) and not writes:
                            return response(tool="save")
                        return response("done")

                    p, d = setup(send, tools=[(save, "approve")], max_calls=maximum)
                    rt = p.runtime(d, options=kit.agentic(model=kit.ModelOptions(retries=1)))
                    s = rt.sessions(self.store, namespace=f"{cause}-{maximum}")
                    if cause is ContextOverflow:
                        await s.ask("s", "prev", "previous")
                    out = await s.ask("s", "r", "save")
                    if maximum == 2 and cause:
                        self.assertEqual(out["status"], "allow")
                        self.assertEqual(writes, [])
                        self.assertEqual(names(sent[-1]), [])
                    else:
                        self.assertEqual(out["status"], "pending")
                        out = await s.decide("s", "r", out["action"], approve=True, actor="owner")
                        self.assertEqual(out["status"], "allow", out)
                        self.assertEqual(writes, [out["actions"][0]["action"]])
                    self.assertEqual(len(sent), out["runtime"]["model_requests"])
                    self.assertLessEqual(len(sent), maximum)
                    self.assertEqual(await s.ask("s", "r", "save"), out)

    async def test_overflow_can_shrink_to_plain_answer_without_history(self):
        sent = []

        def read() -> int:
            raise AssertionError("no budget")

        def send(body):
            sent.append(body)
            if len(sent) == 1:
                raise ContextOverflow()
            return response("clarify")

        p, d = setup(send, tools=[(read, "read")], max_calls=2)
        rt = p.runtime(d, options=kit.agentic())
        result = await rt.ask("go")
        self.assertEqual(result.get("answer"), "clarify", result)
        self.assertEqual([names(x) for x in sent], [["read"], []])

    async def test_final_contract_survives_retry(self):
        for mode in ("tool", "native", "ebnf"):
            with self.subTest(mode=mode):
                sent = []

                def read() -> int:
                    raise AssertionError("no budget")

                def send(body):
                    sent.append(body)
                    if len(sent) == 1:
                        raise ConnectionError
                    if mode == "tool":
                        return response(tool="final_result", code="ok")
                    return response('{"code":"ok"}')

                p, d = setup(send, tools=[(read, "read")], max_calls=2)
                phase = "always" if mode == "tool" else "final"
                p.register_contract("out", contract(mode, constraint_phase=phase))
                d.contract = "out"
                rt = p.runtime(d, options=kit.agentic(model=kit.ModelOptions(retries=1)))
                out = await rt.ask("go")
                self.assertEqual(names(sent[-1]), ["final_result"] if mode == "tool" else [])
                if mode != "tool":
                    self.assertIn("ebnf" if mode == "ebnf" else "response_format", sent[-1])
                self.assertEqual(out.get("reply"), {"code": "ok"}, out)
                self.assertEqual(out["wire"]["rounds"][-1]["visibleTools"], names(sent[-1]))

    async def test_action_after_final_disconnect_and_cancel(self):
        writes, observed, traces = [], [], []

        def save() -> dict:
            writes.append(kit.operation_key.get())
            return {"private": "sensitive"}

        def send(body):
            if writes:
                raise ConnectionError
            return response(tool="save")

        def observe(name, **fields):
            if name == "on_session_status":
                observed.append(fields)
                raise RuntimeError("observer offline")

        p, d = setup(send, tools=[(save, "allow")], max_calls=2,
                     observe=observe, trace_sink=kit.TraceSink(traces.append))
        s = p.runtime(d, options=kit.agentic()).sessions(self.store, namespace="disconnect")
        with self.assertLogs("agent_runtime.registry", level="WARNING"):
            first = await s.ask("s", "r", "save")
            resumed = await s.resume("s", "r")
            cancelled = await s.cancel("s", "r", actor="owner")
        self.assertEqual([o["status"] for o in (first, resumed, cancelled)],
                         ["interrupted", "interrupted", "cancelled"])
        self.assertEqual(await s.inspect("s", "r"), cancelled)
        self.assertEqual(await s.ask("s", "r", "save"), cancelled)
        self.assertEqual(len(writes), 1)
        for out in (first, resumed, cancelled):
            self.assertEqual(out["actions"], [{"tool": "save", "action": writes[0], "state": "done"}])
        self.assertEqual([v["status"] for v in observed], ["interrupted", "interrupted", "cancelled"])
        statuses = [v for v in traces if v["kind"] == "session_status"]
        self.assertEqual([v["status"] for v in statuses], [v["status"] for v in observed])
        self.assertEqual({v["turn_id"] for v in observed + statuses}, {first["turn_id"]})
        self.assertNotIn("sensitive", str(observed))

    async def test_rejection_unknown_reconciliation_and_input_binding(self):
        for reject in (True, False):
            writes, sent, states = [], [], []

            def save() -> dict:
                writes.append(kit.operation_key.get())
                raise TimeoutError

            def send(body):
                sent.append(body)
                return response("ok") if writes else response(tool="save")

            def observe(name, **fields):
                if name == "on_session_status":
                    states.append(fields["status"])

            p, d = setup(send, tools=[(save, "approve")], observe=observe)
            s = p.runtime(d, options=kit.agentic()).sessions(self.store, namespace=f"approve-{reject}")
            pending = await s.ask("s", "r", "save", input_key="A", context="now")
            self.assertEqual(pending["actions"][0]["state"], "not_executed")
            self.assertEqual(pending, await s.ask("s", "r", "save", input_key="A", context="later"))
            with self.assertRaises(Conflict):
                await s.ask("s", "r", "save", input_key="B")
            out = await s.decide("s", "r", pending["action"], approve=not reject, actor="user")
            if reject:
                self.assertEqual(states, ["pending", "rejected"])
                self.assertEqual(out["actions"][0]["state"], "not_executed")
                self.assertEqual(writes, [])
            else:
                self.assertEqual(out["actions"][0]["state"], "unknown")
                with self.assertRaises(Conflict):
                    await s.cancel("s", "r", actor="user")
                out = await s.reconcile("s", "r", out["action"], actor="user", result={"ok": True})
                self.assertEqual(out["actions"][0]["state"], "done")
                self.assertEqual(states, ["pending", "unknown", "allow"])
                self.assertEqual(writes, [pending["action"]])
            self.assertEqual(await s.resume("s", "r"), out)
            with self.assertRaises(Conflict):
                await s.ask("s", "r", "save")
            self.assertEqual(len(sent), 1 if reject else 2)

    async def test_history_and_referenced_replay(self):
        for layout in ("packed", "messages"):
            for limit in (150, 170):
                with self.subTest(layout=layout, limit=limit):
                    sent = []

                    def send(body):
                        if "逐轮缩写" in body["messages"][0]["content"]:
                            return response('{"1":"OLD1","2":"OLD2"}')
                        sent.append(body)
                        question = body["messages"][-1]["content"]
                        if question == "Q4":
                            return response("done")
                        return response(("CURRENT333" if question == "Q3" else "early") + "a" * 240)

                    p, d = setup(send)
                    policy = kit.segmented_history(layout=layout, keep_first=0, keep_recent=1, block_size=2)
                    opts = kit.agentic(context=kit.ContextOptions(history=policy, input_limit=limit))
                    s = p.runtime(d, options=opts).sessions(self.store, namespace=f"{layout}-{limit}")
                    for n in range(1, 4):
                        await s.ask("s", str(n), f"Q{n}")
                    self.assertTrue(await s.compress("s"))
                    await s.ask("s", "4", "Q4")
                    self.assertIn("CURRENT333", str(sent[-1]["messages"]))
                    out = await s.ask("s", "5", "Q4", reference=1)
                    self.assertEqual(out["status"], "allow", out)
                    self.assertIn("referenced", str(sent[-1]))
                    self.assertIn("early" + "a" * 240, str(sent[-1]))
                    self.assertEqual(await s.ask("s", "5", "Q4", reference=1), out)
                    with self.assertRaises(Conflict):
                        await s.ask("s", "5", "Q4", reference=2)
                    self.assertEqual(len(sent), 5)

    async def test_missing_evidence_is_terminal_and_format_errors_can_retry(self):
        for mode in ("native", "ebnf"):
            for case in ("direct", "absent", "wrong", "failed", "zero", "retry"):
                with self.subTest(mode=mode, case=case):
                    sent, reads = [], []

                    def inventory(sku: str) -> dict:
                        reads.append(sku)
                        return {"ok": case != "failed", "quantity": 0}

                    def send(body):
                        sent.append(body)
                        if "inventory" in names(body) and not reads:
                            if case in ("direct", "absent"):
                                return response("draft")
                            return response(tool="inventory", sku="B" if case == "wrong" else "A")
                        if case == "retry" and len(sent) == 2:
                            return response('{"quantity":1}')
                        return response(json.dumps({"quantity": None if case == "direct" else 0}))

                    def validate(output, events):
                        if case == "direct":
                            return output
                        results = kit.tool_results(events, "inventory", arguments={"sku": "A"})
                        if not results:
                            raise kit.MissingEvidence("No matching inventory read")
                        if results[-1]["quantity"] != output.quantity:
                            raise ModelRetry("Use the returned quantity")
                        return output

                    p, d = setup(send, tools=[(inventory, "read")], max_calls=5)
                    kwargs = {"ebnf": 'root ::= "{" [^}]+ "}"'} if mode == "ebnf" else {}
                    p.register_contract("out", kit.OutputContract(
                        Stock, lambda o: o.model_dump_json(), lambda o, t: o.model_dump(),
                        validate=validate, mode=mode, constraint_phase="final", **kwargs,
                    ))
                    d.contract = "out"
                    opts = kit.agentic(tools=kit.ToolOptions(business_calls=1, helper_calls=0))
                    rt = p.runtime(d, options=opts)
                    if mode == "native":
                        out = await rt.ask("stock A")
                    else:
                        s = rt.sessions(self.store, namespace=case)
                        out = await s.ask("s", "r", "stock A")
                        self.assertEqual(out, await s.ask("s", "r", "stock A"))
                    if case in ("absent", "wrong", "failed"):
                        self.assertEqual((out["status"], out["stop_reason"]), ("hold", "missing_evidence"))
                        self.assertFalse(out.get("answer"))
                    else:
                        self.assertEqual(out.get("reply"), {"quantity": None if case == "direct" else 0})
                    self.assertIn("ebnf" if mode == "ebnf" else "response_format", sent[1])
                    self.assertFalse(names(sent[1]))
                    self.assertEqual(len(sent), 3 if case == "retry" else 2)
                    self.assertEqual(len(reads), 0 if case in ("absent", "direct") else 1)

    async def test_reuse_after_other_tools_and_replay(self):
        sent, reads, writes = [], [], []

        def inventory(sku: str) -> dict:
            reads.append(sku)
            return {"sku": sku, "quantity": 478291, "private": "hidden"}

        def save() -> str:
            writes.append(kit.operation_key.get())
            return "saved"

        def send(body):
            sent.append(body)
            if len(sent) in (1, 3):
                return response(tool="inventory", sku="A")
            if len(sent) == 2:
                return response(tool="inventory", sku="B")
            if len(sent) == 4:
                return response(tool="save")
            return response("done")

        def redact(value, ctx, default):
            if ctx.tool == "inventory":
                return {"sku": value["sku"], "quantity": value["quantity"], "note": "x" * 540}
            return value

        p, d = setup(send, tools=[(inventory, "read"), (save, "approve")])
        p.register_context_step("redact", stage="receipt", fn=redact)
        opts = kit.agentic(
            tools=kit.ToolOptions(rules=[kit.reuse_stable_reads(), kit.reserve_final_answer()]),
            context=kit.ContextOptions(input_limit=680),
        ).with_step("receipt", wrap="redact")
        s = p.runtime(d, options=opts).sessions(self.store, namespace="stable-replay")
        pause = await s.ask("s", "r", "go")
        self.assertEqual(pause["status"], "pending", pause)
        out = await s.decide("s", "r", pause["action"], approve=True, actor="owner")
        self.assertEqual(out["status"], "allow", out)
        self.assertEqual((reads, writes, len(sent)), (["A", "B"], [pause["action"]], 5))
        self.assertNotIn("hidden", str(sent))
        messages = sent[-1]["messages"]
        calls = [call["id"] for m in messages for call in m.get("tool_calls", [])]
        answers = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(calls, [a["tool_call_id"] for a in answers])
        self.assertEqual(json.loads(answers[2]["content"])["sku"], "A")
        self.assertIn("478291", answers[2]["content"])

    async def test_final_attempt_denies_unoffered_write_and_supports_opt_out(self):
        for reserve in (True, False):
            writes, sent = [], []

            def save() -> int:
                writes.append(1)
                return 1

            def send(body):
                sent.append(body)
                if len(sent) == 1:
                    raise ConnectionError
                return response(tool="save")

            p, d = setup(send, tools=[(save, "allow")], max_calls=2)
            opts = kit.agentic(model=kit.ModelOptions(retries=1),
                               tools=kit.ToolOptions(rules=[kit.reserve_final_answer()] if reserve else []))
            s = p.runtime(d, options=opts).sessions(self.store, namespace=f"reserve-{reserve}")
            out = await s.ask("s", "r", "save")
            self.assertEqual("save" in names(sent[1]), not reserve)
            self.assertEqual(writes, [] if reserve else [1])
            if reserve:
                self.assertEqual(out["error_category"], "access_denied")

    async def test_active_and_cancelled_input_keys(self):
        started, release = asyncio.Event(), asyncio.Event()
        sent = []

        async def send(body):
            sent.append(body)
            started.set()
            await release.wait()
            raise ConnectionError

        p, d = setup(send)
        s = p.runtime(d, options=kit.agentic()).sessions(self.store, namespace="identity")
        task = asyncio.create_task(s.ask("s", "r", "go", input_key="one"))
        try:
            await asyncio.wait_for(started.wait(), 5)
            with self.assertRaises(Conflict):
                await s.ask("s", "r", "go", input_key="two")
        finally:
            release.set()
            await task
        with self.assertRaises(Conflict):
            await s.ask("s", "r", "go", input_key="two")
        out = await s.cancel("s", "r", actor="owner")
        self.assertEqual(out, await s.ask("s", "r", "go", input_key="one", context="updated"))
        with self.assertRaises(Conflict):
            await s.ask("s", "r", "go", input_key="two")
        self.assertEqual(len(sent), 1)

    async def test_legacy_archive_and_stale_approval(self):
        writes = []

        def save() -> int:
            writes.append(1)
            return 1

        p, d = setup(lambda body: response(tool="save"), tools=[(save, "approve")], max_calls=2)
        s = p.runtime(d, options=kit.agentic()).sessions(self.store, namespace="legacy")
        pause = await s.ask("s", "r", "go")

        def legacy(state, old):
            run = state["active"]
            run.pop("input_digest")
            run["models"]["1"].pop("projectedAttempt")
            run["models"]["1"]["attempts"] = run["modelAttempts"] = 2
            return None, None

        await s._edit("s", "r", legacy)
        out = await s.decide("s", "r", pause["action"], approve=True, actor="owner")
        self.assertEqual(out["status"], "interrupted")
        self.assertIn("未执行写入", out["error"])
        self.assertEqual(writes, [])

        def archived(state, old):
            result = dict(status="cancelled", request="old")
            audit = {"1/x": dict(mode="allow", op="save", state="done", action="known", value="private")}
            return None, dict(text="first", result=result, audit=audit)

        await s._edit("older", "old", archived)
        replay = await s.ask("older", "old", "first")
        self.assertEqual(replay, await s.inspect("older", "old"))
        self.assertEqual(replay["actions"], [dict(tool="save", action="known", state="done")])
        self.assertNotIn("private", str(replay))

    async def test_generated_history_and_opaque_host_context(self):
        sent = []
        p, d = setup(lambda body: sent.append(body) or response("done"))
        rt = p.runtime(d, options=kit.agentic(context=kit.ContextOptions(input_limit=170)))
        rows = [dict(seq=i, user=f"Q{i}", answer="CURRENT333" + "x" * 180) for i in range(1, 4)]
        note = kit.history.compose(rows, {1: "a" * 110, 2: "b" * 110},
                                   policy=kit.segmented_history(layout="messages"))
        opaque = {"role": "user", "content": '{"history":[{"answer_summary":"KEEP"}]}'}
        result = await rt.ask("now", context_note=[*note, opaque])
        self.assertEqual(result["status"], "allow", result)
        self.assertIn("CURRENT333", str(sent[-1]))
        self.assertIn("KEEP", str(sent[-1]))
        self.assertNotIn("a" * 110, str(sent[-1]))

    async def test_unfit_evidence_holds_before_an_unsupported_answer(self):
        sent = []

        def read() -> str:
            return "x" * 5000

        def send(body):
            sent.append(body)
            return response(tool="read") if len(sent) == 1 else response("unguarded")

        p, d = setup(send, tools=[(read, "read")])
        opts = kit.agentic(context=kit.ContextOptions(input_limit=400, receipts=None))
        result = await p.runtime(d, options=opts).ask("go")
        self.assertEqual((result["status"], result["stop_reason"], len(sent)),
                         ("hold", "missing_evidence", 1))

    def test_only_actual_matching_successful_receipts(self):
        base = dict(kind="local", op="read", args={"id": 0, "optional": 1})
        cases = [dict(result=value) for value in (None, 0, [], {"ok": False}, {"success": False}, {"error": "no"})]
        cases.extend([dict(result=42, progress="duplicate"), dict(result=42, progress="invalid"),
                      dict(kind="tool_error"), dict(result=42, args={"id": False}),
                      dict(result=42, args={}), dict(result=42, op="other")])
        events = [{**base, **extra} for extra in cases]
        self.assertEqual(kit.tool_results(events, "read", arguments={"id": 0}), [None, 0, []])
