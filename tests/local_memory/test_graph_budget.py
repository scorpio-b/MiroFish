"""Single explicit length recovery in the Graphiti client; no network calls."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from openai import APITimeoutError

from memory_local.runtime import GraphJSONClient, LLMConfig, memory_model_client


class TestGraphBudget(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def reply(reason="stop", content="{}", *, used=4096, inputs=3000):
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=inputs, completion_tokens=used,
                                                     total_tokens=inputs + used))

    async def asyncSetUp(self):
        self.send = AsyncMock()
        api = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.send)))
        self.adapter = GraphJSONClient(config=LLMConfig(model="deepseek-flash", temperature=0),
                                       client=api, structured_output_mode="json_object", max_tokens=4096)

    async def call(self, limit=4096):
        return await self.adapter.generate_response([SimpleNamespace(role="system", content="private-content"),
                                                     SimpleNamespace(role="user", content="source")],
                                                    max_tokens=limit)

    async def test_no_sdk_retry(self):
        async with memory_model_client(api_key="offline", base_url="http://127.0.0.1:1/v1") as client:
            self.assertEqual(client.max_retries, 0)
            self.assertEqual(client.timeout, 90)

    async def test_sdk_uses_bounded_read_window_without_replaying_timeouts(self):
        # Inject elapsed time at HTTP transport, including B33 #237. No real sleeps.
        sent = []
        delays = iter([103.894, 103.894, 241])

        async def handle(request):
            settings = request.extensions["timeout"]
            sent.append((json.loads(request.content)["max_tokens"], settings))
            if next(delays) > settings["read"]:
                raise httpx.ReadTimeout("fixture", request=request)
            return httpx.Response(200, json={
                "id": "offline", "object": "chat.completion", "model": "deepseek-flash",
                "created": 1, "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "{}"}}],
            })

        with patch("memory_local.runtime.httpx") as transport:
            transport.AsyncClient.side_effect = lambda **kw: httpx.AsyncClient(
                transport=httpx.MockTransport(handle), **kw)
            client = memory_model_client(api_key="offline", base_url="http://127.0.0.1:1/v1")
        async with client:
            self.adapter = GraphJSONClient(config=LLMConfig(model="deepseek-flash", temperature=0),
                                           client=client, structured_output_mode="json_object", max_tokens=4096)
            self.assertEqual(await self.call(16384), {})
            for limit in (4096, 32768):
                with self.assertRaises(APITimeoutError):
                    await self.call(limit)
        self.assertEqual([n for n, _ in sent], [16384, 4096, 32768])
        self.assertEqual([s["read"] for _, s in sent], [16384 / 96, 90, 240])
        for _, settings in sent:
            for field in ("connect", "write", "pool"):
                self.assertEqual(settings[field], 90)

    async def test_b30_receipt_with_synthetic_content(self):
        # Same counts as B30 #102; even valid-looking partial JSON is not a result.
        partial = self.reply("length", '{"done":false}', inputs=6028, used=16384)
        self.send.side_effect = [partial, self.reply(content='{"done":true}')]
        with self.assertLogs("memory_local.runtime", level="WARNING") as logs:
            self.assertEqual(await self.call(16384), {"done": True})
        first, second = [call.kwargs for call in self.send.await_args_list]
        self.assertEqual(first["max_tokens"], 16384)
        self.assertEqual(first.pop("timeout").read, 16384 / 96)
        self.assertEqual(second.pop("timeout").read, 20480 / 96)
        self.assertEqual(second, dict(first, max_tokens=20480))
        self.assertIn("next_limit=20480", str(logs.output))

    async def test_known_length_retries_with_only_the_budget_changed(self):
        self.send.side_effect = [self.reply("length", '{"partial":true}'), self.reply(content='{"done":true}')]
        with self.assertLogs("memory_local.runtime", level="WARNING") as logs:
            self.assertEqual(await self.call(), {"done": True})
        self.assertNotIn("private-content", str(logs.output))
        self.assertIn("graph_truncated", str(logs.output))
        first, second = [call.kwargs for call in self.send.await_args_list]
        self.assertEqual(first["max_tokens"], 4096)
        self.assertEqual(second, dict(first, max_tokens=5596))

    async def test_refusal_takes_precedence_over_valid_json_or_length(self):
        for finish in ("stop", "length"):
            result = self.reply(finish)
            result.choices[0].message.refusal = "refused"
            self.send.return_value = result
            with self.assertRaisesRegex(ValueError, "refused"):
                await self.call()
        self.assertEqual(self.send.await_count, 2)

    async def test_second_truncation_stops(self):
        self.send.side_effect = [self.reply("length", "", inputs=30000), self.reply("length", "", used=8192)]
        with self.assertLogs("memory_local.runtime", level="WARNING"), self.assertRaises(ValueError):
            await self.call()
        self.assertEqual([call.kwargs["max_tokens"] for call in self.send.await_args_list], [4096, 8192])

    async def test_usage_must_balance_before_retry(self):
        for total in (None, 1, True):
            self.send.reset_mock()
            partial = self.reply("length")
            partial.usage.total_tokens = total
            self.send.side_effect = [partial, self.reply()]
            with self.assertRaises(ValueError):
                await self.call()
            self.send.assert_awaited_once()

    async def test_no_replay_without_proven_budget_exhaustion(self):
        partial = self.reply("length")
        partial.usage = None
        for reply in (partial, TimeoutError(), self.reply("length", "", used=5), self.reply("stop", ""),
                      self.reply("stop", "{"), self.reply("content_filter", "{}")):
            self.send.reset_mock()
            self.send.side_effect = [reply]
            with self.assertRaises((ValueError, TimeoutError)):
                await self.call()
            self.send.assert_awaited_once()


    async def test_timeout_after_expansion_is_not_retried(self):
        self.send.side_effect = [self.reply("length"), TimeoutError(), self.reply()]
        with self.assertLogs("memory_local.runtime", level="WARNING"), self.assertRaises(TimeoutError):
            await self.call()
        self.assertEqual(self.send.await_count, 2)
