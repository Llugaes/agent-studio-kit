"""Host-owned cache behavior under sparse history, partial failures and delayed replies."""

import asyncio
import json
import unittest
from unittest.mock import Mock

from agent_runtime import TraceSink, segmented_history, shorten_answers
from agent_runtime.segment_cache import CachedBlock, SegmentQueue


class SegmentedCache(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.rows = [
            dict(seq=i, user="q", answer="original " * 20, internal="not a prompt")
            for i in (1, 3, 5, 9, 13, 17, 21, 24)
        ]
        self.policy = segmented_history(
            block_size=3, keep_recent=1, compress=shorten_answers(retry_s=10)
        )
        self.saved = {}
        self.attempts = []
        self.batches = []
        self.claim = Mock(return_value=[])

        def save(owner, key, lease, summaries, costs, retry_at):
            self.attempts.append(costs[-1])
            self.saved[key] = CachedBlock(summaries, retry_at, costs[-1]["truncated"])
            return True

        self.queue = SegmentQueue(
            self.policy, claim=self.claim, save=save,
            measure=lambda usage, ms: {"billed": usage["tokens"]},
        )

    async def generate(self, material):
        self.assertNotIn("internal", str(material))
        ids = [seq for seq, _, _ in material]
        self.batches.append(ids)
        return {
            "usage": {"tokens": 11},
            "choices": [{
                "finish_reason": "length" if ids == [3, 5, 9] else "stop",
                "message": {"content": json.dumps({str(i): "ok" for i in ids})},
            }],
        }

    def prepare(self, **options):
        return self.queue.prepare_history(
            "session", self.rows, self.saved, generate=self.generate,
            cache_key=lambda material: ",".join(str(x[0]) for x in material), **options
        )

    async def test_host_compress_signature_with_background_tracing(self):
        class HostQueue(SegmentQueue):
            async def compress(self, owner, key, rows, generate, model):
                await asyncio.sleep(0)  # Let both jobs enter the host before either reads its trace.
                return await super().compress(owner, key, rows, generate, model)

        records = []
        queue = HostQueue(
            self.policy, claim=self.claim, save=self.queue.save, measure=self.queue.measure,
            trace_sink=TraceSink(records.append),
        )
        receipts = {"first": {}, "second": {}}
        for turn, seq in (("first", 13), ("second", 17)):
            queue.prepare_history(
                turn, self.rows, self.saved, generate=self.generate, turn_id=turn,
                include=lambda row, seq=seq: row["seq"] == seq, receipt=receipts[turn],
            )
        await queue.drain()

        for receipt in receipts.values():
            self.assertEqual(receipt["status"], "finished")
            self.assertTrue(receipt["accepted"])
        self.assertCountEqual(self.batches, [[13], [17]])
        self.assertEqual(len(records), 2)
        self.assertTrue(all(record["applied"] for record in records))
        self.assertEqual(
            {record["turn_id"]: record["summary"] for record in records},
            {"first": {"13": "ok"}, "second": {"17": "ok"}},
        )

    async def test_refused_summary_keeps_original_and_cost(self):
        async def refused(material):
            data = await self.generate(material)
            data["choices"][0]["message"]["refusal"] = "declined"
            return data

        receipt = {}
        self.queue.prepare_history(
            "session", self.rows, self.saved, generate=refused,
            include=lambda row: row["seq"] == 13, receipt=receipt,
        )
        await self.queue.drain()
        self.assertEqual((receipt["accepted"], receipt["truncated"], receipt["billed"]), (False, False, 11))
        self.assertIsNone(next(iter(self.saved.values())).summaries)

    async def test_truncation_backoff_split_and_independent_hits(self):
        self.assertEqual(self.prepare(), {})
        await self.queue.drain()
        self.assertEqual(self.prepare(), {})
        await self.queue.drain()
        later = {13: "ok", 17: "ok", 21: "ok"}
        self.assertEqual(self.prepare(), later)
        self.assertFalse(self.queue.pending)
        self.saved["3,5,9"] = CachedBlock(None, 0, True)
        self.assertEqual(self.prepare(), later)
        await self.queue.drain()
        self.assertEqual(self.prepare(), {3: "ok", **later})
        await self.queue.drain()
        self.assertEqual(self.prepare(), {3: "ok", 5: "ok", 9: "ok", **later})
        self.assertEqual(self.batches, [[3, 5, 9], [13, 17, 21], [3], [5, 9]])
        self.assertEqual([a["accepted"] for a in self.attempts], [False, True, True, True])
        self.assertEqual([a["billed"] for a in self.attempts], [11] * 4)

    async def test_only_cached_summaries_are_returned_and_claim_is_required(self):
        self.saved["3,5,9"] = CachedBlock({"3": "partial"})
        self.claim.return_value = None
        receipt = {}
        self.assertEqual(self.prepare(receipt=receipt), {})
        await self.queue.drain()
        self.assertEqual(receipt, {"status": "claimed_elsewhere"})
        self.assertFalse(self.batches)
        self.assertFalse(self.attempts)

    async def test_a_truncated_singleton_does_not_split_or_block_other_rows(self):
        self.saved["3"] = CachedBlock(None, 0, True)
        self.saved["13"] = CachedBlock({"13": "ok"})
        self.assertEqual(self.prepare(include=lambda row: row["seq"] in (3, 13)), {13: "ok"})
        await self.queue.drain()
        self.assertEqual(self.batches, [[3]])
        self.assertFalse(self.queue.pending)
