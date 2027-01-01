"""Release checks for refused decisions and actual usage across durable replay."""
import json
import tempfile
import unittest
from pathlib import Path

import agent_runtime as kit
from agent_runtime.business_sessions import Conflict
from agentic_test import response, setup
from runtime_test import contract


INTERRUPTIONS = ("abort", "server_interrupted", "aborted", "insufficient_system_resource")


def reply(signal, *, text=None, tool=None, **args):
    data = response(text, tool, **args)
    # Reused response IDs must never collapse distinct provider requests.
    data["usage"] = dict(prompt_tokens=81, completion_tokens=8, total_tokens=89)
    choice = data["choices"][0]
    if signal in ("refusal", "empty"):
        choice["message"]["refusal"] = "private reason" if signal == "refusal" else None
    elif signal:
        choice["finish_reason"] = signal
    return data


class ResponseSafety(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp) / "sessions.db"
        kit.SQLStore(self.path).install()

    def sessions(self, runtime, namespace):
        return runtime.sessions(kit.SQLStore(self.path), namespace=namespace)

    async def test_filtered_or_refused_final_is_terminal_for_every_contract(self):
        for mode in ("tool", "native", "ebnf"):
            for signal in ("content_filter", "refusal", "empty"):
                with self.subTest(mode=mode, signal=signal):
                    sent = []

                    def send(body):
                        sent.append(body)
                        if mode == "tool":
                            return reply(signal, tool="final_result", code="ok")
                        return reply(signal, text='{"code":"ok"}')

                    project, definition = setup(send)
                    project.register_contract("out", contract(mode))
                    definition.contract = "out"
                    result = await project.runtime(definition).ask("go")
                    self.assertEqual(len(sent), 1)
                    self.assertEqual(result["usage"]["input"], 81)
                    if signal == "empty":
                        self.assertEqual(result["reply"], {"code": "ok"})
                    else:
                        self.assertEqual((result["status"], result["stop_reason"]), ("hold", signal))
                        self.assertFalse(result["answer"])
                        self.assertNotIn("reply", result)
                        self.assertNotIn("private reason", str(result))

    async def test_blocked_verification_stops_without_returning_the_draft(self):
        for signal in ("content_filter", "refusal"):
            with self.subTest(signal=signal):
                sent = []

                def send(body):
                    sent.append(body)
                    if len(sent) == 1:
                        return reply(None, text="draft")
                    return reply(signal, text='{"rows":[{"line":1,"kind":"free","refs":[],"reason":""}]}')

                policies = {"verification": {"id": "claims", "params": {}}}
                project, definition = setup(send, policies=policies)
                session = self.sessions(project.runtime(definition), signal)
                result = await session.ask("s", "r", "go")
                self.assertEqual((result["status"], result["stop_reason"]), ("hold", signal))
                self.assertFalse(result["answer"])
                self.assertEqual(result["usage"]["count"], 2)
                self.assertEqual(await session.resume("s", "r"), result)
                self.assertEqual(len(sent), 2)

    async def test_rejected_decision_cannot_create_or_repeat_an_action(self):
        for mode in ("allow", "approve", "read"):
            for signal in ("content_filter", "refusal"):
                for step in (1, 2):
                    with self.subTest(mode=mode, signal=signal, step=step):
                        await self.check_action(mode, signal, step)

    async def check_action(self, mode, signal, step):
        sent, writes = [], []

        def save() -> int:
            writes.append(kit.operation_key.get())
            return 1

        def send(body):
            sent.append(body)
            flag = signal if len(sent) == step else None
            if len(sent) == 1:
                return reply(flag, tool="save")
            return reply(flag, text="done")

        project, definition = setup(send, tools=[(save, mode)])
        runtime = project.runtime(definition, options=kit.agentic())
        session = self.sessions(runtime, f"{mode}-{signal}-{step}")
        result = await session.ask("s", "r", "first question")
        if mode == "approve" and step == 2:
            self.assertEqual(result["status"], "pending")
            result = await session.decide("s", "r", result["action"], approve=True, actor="owner")
        self.assertEqual(len(writes), step - 1)
        self.assertEqual((result["status"], result["stop_reason"]), ("hold", signal))
        self.assertEqual(result["usage"]["output"], 8 * step)
        expected = ["done"] if step == 2 and mode != "read" else []
        self.assertEqual([item["state"] for item in result["actions"]], expected)
        self.assertEqual(await session.inspect("s", "r"), result)
        self.assertEqual(await session.resume("s", "r"), result)
        self.assertEqual(await session.ask("s", "r", "first question"), result)
        self.assertEqual(len(sent), step)
        next_turn = await session.ask("s", "new", "next question")
        self.assertEqual(next_turn["status"], "allow")
        self.assertNotIn("first question", str(sent[-1]))
        self.assertEqual(len(writes), step - 1)

    async def test_previous_release_pending_action_is_rechecked_on_approval(self):
        for signal in ("content_filter", "refusal", None):
            with self.subTest(signal=signal):
                writes = []

                def save() -> int:
                    writes.append(1)
                    return 1

                def send(body):
                    return reply(None, text="done") if writes else reply(None, tool="save")

                project, definition = setup(send, tools=[(save, "approve")])
                session = self.sessions(project.runtime(definition), f"old-{signal}")
                pending = await session.ask("s", "r", "go")

                def legacy(state, old):
                    run = state["active"]
                    run.pop("modelUsage", None)
                    run["models"]["1"]["response"] = reply(signal, tool="save")
                    return None, None

                await session._edit("s", "r", legacy)
                result = await session.decide("s", "r", pending["action"], approve=True, actor="owner")
                self.assertEqual(writes, [] if signal else [1])
                self.assertEqual(result["status"], "hold" if signal else "allow")
                self.assertEqual(result["usage"]["count"], 1 if signal else 2)
                self.assertEqual(result["actions"][0]["state"], "not_executed" if signal else "done")
                with self.assertRaises(Conflict):
                    await session.decide("s", "r", pending["action"], approve=True, actor="owner")

    async def test_usage_survives_truncation_reopen_cancel_and_repeated_resume(self):
        for mode in ("allow", "approve", "read"):
            for cancel in (True, False):
                with self.subTest(mode=mode, cancel=cancel):
                    await self.check_usage(mode, cancel)

    async def check_usage(self, mode, cancel):
        seen, writes, events = [], [], []

        def save() -> int:
            writes.append(1)
            return 1

        def observe(event, **fields):
            if event == "after_model_call":
                events.append((fields["input"], fields["output"]))

        def send(body):
            seen.append(body)
            if len(seen) == 1:
                return reply(None, tool="save")
            data = reply("length" if len(seen) < 4 else None, text="done")
            data["usage"]["prompt_tokens"] = len(seen)
            data["usage"]["total_tokens"] = len(seen) + 8
            return data

        project, definition = setup(send, tools=[(save, mode)], observe=observe)
        runtime = project.runtime(definition, options=kit.agentic())

        def reopen():
            return self.sessions(runtime, f"{mode}-{cancel}")

        async def check(result, status, count):
            self.assertEqual(result["status"], status)
            self.assertEqual(result, await reopen().inspect("s", "r"))
            usage = result["usage"]
            self.assertEqual([(row["input"], row["output"]) for row in usage["calls"]], events)
            self.assertEqual((usage["count"], len(seen)), (count, count))
            self.assertEqual(usage["input"], sum(i for i, _ in events))
            self.assertEqual(usage["output"], count * 8)

        first = await reopen().ask("s", "r", "save")
        if mode == "approve":
            await check(first, "pending", 1)
            first = await reopen().decide("s", "r", first["action"], approve=True, actor="owner")
        await check(first, "interrupted", 2)
        await check(await reopen().resume("s", "r"), "interrupted", 3)
        if cancel:
            last = await reopen().cancel("s", "r", actor="owner")
            await check(last, "cancelled", 3)
        else:
            last = await reopen().resume("s", "r")
            await check(last, "allow", 4)
        self.assertEqual(await reopen().ask("s", "r", "save"), last)
        self.assertEqual(len(seen), last["usage"]["count"])
        self.assertEqual(writes, [1])

    async def test_first_truncation_keeps_cost_without_saving_a_decision(self):
        for options in (None, kit.agentic()):
            with self.subTest(managed_options=bool(options)):
                project, definition = setup(lambda body: reply("length", text="partial"))
                runtime = project.runtime(definition, options=options)
                session = self.sessions(runtime, f"length-{bool(options)}")
                result = await session.ask("s", "r", "go")
                self.assertEqual(result["status"], "interrupted")
                self.assertEqual(result["usage"]["input"], 81)
                self.assertEqual(await session.inspect("s", "r"), result)
                models = await session._edit("s", "r", lambda state, old: (state["active"]["models"], None))
                self.assertEqual(models, {})

    async def test_managed_summaries_do_not_replace_history_with_blocked_text(self):
        for segmented in (True, False):
            for signal in ("content_filter", "refusal", "empty", *INTERRUPTIONS):
                with self.subTest(segmented=segmented, signal=signal):
                    await self.check_summary(segmented, signal)

    async def check_summary(self, segmented, signal):
        sent = []
        compressing = False

        def send(body):
            sent.append(body)
            if not compressing:
                return reply(None, text="original answer " * 30)
            summary = json.dumps({"2": "marker", "3": "marker"}) if segmented else "marker"
            return reply(signal, text=summary)

        project, definition = setup(send)
        settings = kit.shorten_answers(retries=0)
        if segmented:
            history = kit.segmented_history(keep_recent=1, block_size=2, compress=settings)
        else:
            history = kit.HistoryOptions(mode="manual", compress=settings)
        opts = kit.agentic(context=kit.ContextOptions(history=history))
        session = self.sessions(project.runtime(definition, options=opts), f"{segmented}-{signal}")
        for i in range(1, 5):
            result = await session.ask("s", str(i), f"question {i}")
            self.assertEqual(result["status"], "allow")
        compressing = True
        applied = await session.compress("s")
        compressing = False
        last = (await session.compression_status("s"))["last"]
        self.assertEqual(last["usage"]["input"], 81)
        self.assertEqual(applied, signal == "empty")
        await session.ask("s", "next", "after compression")
        self.assertEqual("marker" in str(sent[-1]), applied)
        if not applied:
            self.assertIn("original answer", str(sent[-1]))
