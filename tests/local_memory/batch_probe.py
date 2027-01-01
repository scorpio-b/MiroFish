"""Exercise the six internal batch operations and restart without a provider."""
import asyncio
from pathlib import Path
import secrets
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from neo4j import AsyncGraphDatabase
import httpx

from registry_probe import ONTOLOGY, LocalMemoryClient, isolated_neo, record, serve
from memory_local.batches import sha


def prepare(client, name, texts):
    graph = client.graph.create(graph_id=name, name="库房")
    client.graph.set_ontology(graph.graph_id, ONTOLOGY)
    op = sha(name + ":" + sha("\0".join(texts)))
    batch = client.batch.create(metadata=dict(
        graph_id=name, mirofish_operation_id=op, chunk_count=len(texts)))
    items = [SimpleNamespace(graph_id=name, metadata=dict(
        chunk_index=i, chunk_sha256=sha(text), mirofish_operation_id=op), data=text)
        for i, text in enumerate(texts)]
    return batch.batch_id, items


class Writer:
    def __init__(self):
        self.calls = []
        self.verified = []

    async def extract(self, options, item):
        assert "Keeper" in options["entity_types"]
        self.calls.append(item["text"])
        if item["text"] == "结果未知":
            raise TimeoutError()
        return dict(episode=item["item_id"], nodes=[], edges=[])

    async def verify(self, group, item):
        self.verified.append(item["text"])
        if item["text"] == "断电" and self.verified.count("断电") == 1:
            raise asyncio.CancelledError()
        assert group.startswith("mf_")
        return item["episode_uuid"]


class BatchProbe(unittest.TestCase):
    def test_receipts(self):
        writer = Writer()
        with TemporaryDirectory(dir=Path.cwd(), prefix="b2batch-") as temp:
            with isolated_neo(Path(temp), record) as (uri, auth):
                asyncio.run(self.exercise(uri, auth, writer))

    async def exercise(self, uri, auth, writer):
        async with AsyncGraphDatabase.driver(uri, auth=auth) as db:
            token = secrets.token_urlsafe()
            async with serve(db, token, writer=writer) as port:
                client = LocalMemoryClient("a", port, token)
                uid = await asyncio.to_thread(self.submit, client, port, token)
            self.assertEqual(writer.calls, ["开始", "断电"])
            with self.assertRaises(FileExistsError):
                from memory_local.registry import GraphRegistry
                await GraphRegistry(db, "a").delete("story")
            async with serve(db, token, writer=writer) as port:
                client = LocalMemoryClient("a", port, token)
                await asyncio.to_thread(self.read, client, uid)
            self.assertEqual(writer.calls, ["开始", "断电", "结束", "首项", "结果未知"])
            self.assertEqual(writer.verified, ["开始", "断电", "断电", "结束", "首项"])
            async with serve(db, token, writer=writer) as port:
                client = LocalMemoryClient("a", port, token)
                await asyncio.to_thread(self.check_unknown, client)
            self.assertEqual(len(writer.calls), 5)

    def submit(self, client, port, token):
        texts = ["开始", "断电", "结束"]
        uid, items = prepare(client, "story", texts)
        self.assertEqual(prepare(client, "story", texts)[0], uid)
        self.assertEqual(client.batch.list(limit=1).batches[0].batch_id, uid)
        with self.assertRaises(httpx.HTTPStatusError):
            LocalMemoryClient("b", port, token).batch.get(batch_id=uid)
        client.batch.add(batch_id=uid, items=items[:1])
        with self.assertRaises(httpx.HTTPStatusError):
            client.batch.process(batch_id=uid)
        changed = SimpleNamespace(graph_id="story", data="篡改",
                                  metadata=dict(items[0].metadata, chunk_sha256=sha("篡改")))
        with self.assertRaises(httpx.HTTPStatusError):
            client.batch.add(batch_id=uid, items=[items[1], changed])
        self.assertEqual(len(client.batch.list_items(batch_id=uid, limit=3).items), 1)
        client.batch.add(batch_id=uid, items=items)
        client.batch.process(batch_id=uid)
        return uid

    def read(self, client, uid):
        client.batch.process(batch_id=uid)
        for _ in range(50):
            if client.batch.get(batch_id=uid).status not in ("queued", "processing"):
                break
            time.sleep(0.1)
        self.assertEqual(client.batch.get(batch_id=uid).status, "succeeded")
        page = client.batch.list_items(batch_id=uid, limit=2)
        self.assertEqual(page.next_cursor, 2)
        rest = client.batch.list_items(batch_id=uid, limit=2, cursor=page.next_cursor)
        self.assertEqual([r.sequence_index for r in page.items + rest.items], [0, 1, 2])
        self.assertTrue(all(i.status == "succeeded" and i.episode_uuid for i in page.items + rest.items))
        self.unknown, items = prepare(client, "another", ["首项", "结果未知", "不得发出"])
        client.batch.add(batch_id=self.unknown, items=items)
        client.batch.process(batch_id=self.unknown)

    def check_unknown(self, client):
        batch = client.batch.process(batch_id=self.unknown)
        self.assertEqual((batch.status, batch.progress.succeeded_items), ("partial", 1))
        items = client.batch.list_items(batch_id=self.unknown, limit=10).items
        self.assertEqual([i.status for i in items], ["succeeded", "claimed", "pending"])
        self.assertEqual(items[1].error, "verification_required")
        client.graph.delete(graph_id="another")
        client.graph.delete(graph_id="another")
        self.assertEqual(len(client.batch.list(limit=10).batches), 1)
        self.assertEqual(client.graph.get("story").name, "库房")
        with self.assertRaises(httpx.HTTPStatusError):
            client.batch.get(batch_id=self.unknown)
        with self.assertRaises(httpx.HTTPStatusError) as conflict:
            client.graph.create(graph_id="another", name="库房")
        self.assertEqual(conflict.exception.response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
