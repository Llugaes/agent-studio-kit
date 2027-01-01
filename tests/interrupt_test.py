"""Release checks for interrupted completions, including decisions saved before upgrade."""
import tempfile
import unittest
from pathlib import Path

import agent_runtime as kit
from agentic_test import setup
from response_test import INTERRUPTIONS, reply


class InterruptedCompletion(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.store = kit.SQLStore(Path(folder) / "sessions.db")
        self.store.install()

    async def test_single_turn_and_cancelled_history_discard_partial_text(self):
        for signal in INTERRUPTIONS:
            with self.subTest(signal=signal):
                sent = []

                def send(body):
                    sent.append(body)
                    if len(sent) <= 2:
                        return reply(signal, text="unfinished draft")
                    return reply(None, text="ok")

                project, definition = setup(send)
                runtime = project.runtime(definition)
                single = await runtime.ask("question")
                self.assertEqual(single["status"], "error")
                self.assertFalse(single["answer"])
                self.assertEqual(single["usage"]["input"], 81)

                session = runtime.sessions(self.store, namespace=signal)
                first = await session.ask("s", "r", "original question")
                self.assertEqual(first["status"], "interrupted")
                cancelled = await session.cancel("s", "r", actor="owner")
                self.assertEqual(cancelled["usage"], first["usage"])
                self.assertEqual(await session.ask("s", "r", "original question"), cancelled)
                following = await session.ask("s", "next", "new question")
                self.assertEqual(following["status"], "allow")
                self.assertEqual(len(sent), 3)
                self.assertNotIn("unfinished draft", str(sent[-1]))
                self.assertNotIn("original question", str(sent[-1]))

    async def test_resume_before_or_after_tool_counts_only_real_attempts(self):
        for signal in INTERRUPTIONS:
            for access in ("read", "allow", "approve"):
                for step in (1, 2):
                    with self.subTest(signal=signal, access=access, step=step):
                        await self.check_resume(signal, access, step)

    async def check_resume(self, signal, access, step):
        sent, executed = [], []

        def run() -> int:
            executed.append(1)
            return 1

        def send(body):
            sent.append(body)
            reason = signal if len(sent) == step else None
            if executed:
                return reply(reason, text="partial" if reason else "done")
            return reply(reason, tool="run")

        project, definition = setup(send, tools=[(run, access)])
        runtime = project.runtime(definition, options=kit.agentic())

        def reopen():
            return runtime.sessions(self.store, namespace=f"{signal}-{access}-{step}")

        async def approve(result):
            self.assertEqual(result["status"], "pending")
            return await reopen().decide("s", "r", result["action"], approve=True, actor="owner")

        first = await reopen().ask("s", "r", "go")
        if access == "approve" and step == 2:
            first = await approve(first)
        self.assertEqual(first["status"], "interrupted")
        self.assertEqual(first, await reopen().inspect("s", "r"))
        self.assertEqual(len(executed), step - 1)
        self.assertEqual((len(sent), first["usage"]["count"]), (step, step))
        self.assertEqual(first["usage"]["input"], 81 * step)
        if step == 1:
            self.assertEqual(first["actions"], [])

        last = await reopen().resume("s", "r")
        if access == "approve" and step == 1:
            last = await approve(last)
        self.assertEqual((last["status"], last["answer"]), ("allow", "done"))
        self.assertEqual(last, await reopen().ask("s", "r", "go"))
        self.assertEqual((len(sent), last["usage"]["count"]), (3, 3))
        self.assertEqual(last["usage"]["input"] + last["usage"]["output"], 267)
        self.assertEqual(executed, [1])

    async def test_legacy_interrupted_approval_never_dispatches_or_rebills(self):
        for signal in INTERRUPTIONS:
            with self.subTest(signal=signal):
                sent, writes = [], []

                def save() -> int:
                    writes.append(1)
                    return 1

                def send(body):
                    sent.append(body)
                    return reply(None, text="done") if writes else reply(None, tool="save")

                project, definition = setup(send, tools=[(save, "approve")])
                session = project.runtime(definition).sessions(self.store, namespace=signal)
                pending = await session.ask("s", "r", "go")

                def legacy(state, old):
                    response = state["active"]["models"]["1"]["response"]
                    response["choices"][0]["finish_reason"] = signal
                    return None, None

                await session._edit("s", "r", legacy)
                result = await session.decide("s", "r", pending["action"], approve=True, actor="owner")
                self.assertEqual(result["status"], "interrupted")
                resumed = await session.resume("s", "r")
                self.assertEqual(resumed["status"], "interrupted")
                cancelled = await session.cancel("s", "r", actor="owner")
                self.assertEqual(cancelled["status"], "cancelled")
                self.assertEqual(cancelled["actions"][0]["state"], "not_executed")
                for receipt in (result, resumed, cancelled):
                    self.assertEqual(receipt["usage"], pending["usage"])
                self.assertEqual((len(sent), writes), (1, []))

    async def test_refusal_takes_precedence_and_other_finish_reasons_still_work(self):
        for reason in (*INTERRUPTIONS, "custom", None):
            with self.subTest(reason=reason):
                data = reply("refusal" if reason in INTERRUPTIONS else None, text="ok")
                choice = data["choices"][0]
                if reason is None:
                    del choice["finish_reason"]
                else:
                    choice["finish_reason"] = reason
                project, definition = setup(lambda body: data)
                result = await project.runtime(definition).ask("go")
                if reason in INTERRUPTIONS:
                    self.assertEqual((result["status"], result["stop_reason"]), ("hold", "refusal"))
                else:
                    self.assertEqual((result["status"], result["answer"]), ("allow", "ok"))
