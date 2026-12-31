"""Neo4j + actual HTTP: lost acknowledgments, ambiguous claims and graph isolation."""
import asyncio
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
import unittest

import httpx
from neo4j import AsyncGraphDatabase

from batch_probe import prepare, Writer
from registry_probe import LocalMemoryClient, isolated_neo, record, serve


def payload(first=0, text="观测灯塔", platform="twitter"):
    return dict(text=text, instant="2026-03-16T08:00:00+08:00",
                metadata=dict(first=first, activity_count=1, platform=platform, first_round=1, last_round=1))


def wait(fn):
    for _ in range(150):
        if fn():
            return
        time.sleep(0.05)
    raise TimeoutError("Activity receipt missing")


class Probe(unittest.TestCase):
    def test_recovery(self):
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            with isolated_neo(Path(temp), record) as (uri, auth):
                asyncio.run(self.exercise(uri, auth))

    async def exercise(self, uri, auth):
        token, writer = secrets.token_urlsafe(), Writer()
        self.scope = dict(graph_id="story", simulation_id="sim", run_id="run")
        async with AsyncGraphDatabase.driver(uri, auth=auth) as db:
            async with serve(db, token, writer=writer) as port:
                client = LocalMemoryClient("a", port, token)
                await asyncio.to_thread(self.first, client, LocalMemoryClient("other", port, token))
            async with serve(db, token, writer=writer) as port:
                await asyncio.to_thread(self.second, LocalMemoryClient("a", port, token))
            self.assertEqual(writer.calls, ["开篇", "断电", "观测灯塔", "观测灯塔", "观测灯塔", "观测灯塔", "结果未知"])
            self.assertEqual(writer.verified.count("断电"), 2)
            rows, _, _ = await db.execute_query("MATCH (a:MiroFishActivity) RETURN count(a) AS n", database_="neo4j")
            self.assertEqual(rows[0]["n"], 0)

    def first(self, client, foreign):
        uid, items = prepare(client, "story", ["开篇"])
        with self.assertRaises(httpx.HTTPStatusError):
            client.submit_activity(self.scope, payload())
        client.batch.add(batch_id=uid, items=items)
        client.batch.process(batch_id=uid)
        wait(lambda: client.batch.get(batch_id=uid).status == "succeeded")
        self.assertTrue(client.check_activity_graph(self.scope))
        self.assertTrue(client.check_activity_graph({"graph_id": "story"}))
        with self.assertRaises(httpx.HTTPStatusError):
            foreign.submit_activity(self.scope, payload())
        client.submit_activity(self.scope, payload(text="断电"))
        wait(lambda: client.list_activities(self.scope)[0]["status"] == "extracted")
        with self.assertRaises(httpx.HTTPStatusError):
            client.graph.delete(graph_id="story")

    def second(self, client):
        scope = self.scope
        wait(lambda: client.list_activities(scope)[0]["status"] == "verified")
        # The stub writer acknowledged an episode without persisting its graph source.
        self.assertFalse(client.check_activity_graph(scope))
        first = client.list_activities(scope)[0]
        self.assertEqual(client.submit_activity(scope, payload(text="断电"))["item_id"], first["item_id"])
        for data in (payload(), payload(text="断电")):
            if data["text"] == "断电":
                data["metadata"]["activity_count"] = 2
            with self.assertRaises(httpx.HTTPStatusError) as conflict:
                client.submit_activity(scope, data)
            self.assertEqual(conflict.exception.response.status_code, 409)
        for data in (payload(1), payload(1), payload(2), payload(platform="reddit")):
            client.submit_activity(scope, data)
        other = dict(scope, run_id="another")
        client.submit_activity(other, payload())
        wait(lambda: client.list_activities(other)[0]["status"] == "verified")
        self.assertEqual(len({r["episode"] for r in client.list_activities(scope)}), 4)
        client.submit_activity(other, payload(1, "结果未知"))
        wait(lambda: client.list_activities(other)[1]["status"] == "review")
        client.submit_activity(other, payload(1, "结果未知"))
        client.submit_activity(other, payload(2, "不能跳过"))
        wait(lambda: client.list_activities(other)[1]["status"] == "review")
        rows = client.list_activities(other)
        self.assertEqual(rows[2]["status"], "queued")
        self.assertEqual(rows[1]["failure_stage"], "claimed")
        self.assertEqual(rows[1]["failure_type"], "TimeoutError")
        self.assertFalse(client.check_activity_graph({"graph_id": "story"}))
        client.graph.create(graph_id="other", name="unrelated")
        self.assertTrue(client.check_activity_graph({"graph_id": "other"}))
        client.graph.delete(graph_id="other")
        # 'review' is visible before a scheduled read-back exits. A busy
        # worker must still reject deletion; only retry a definite conflict.
        def retire():
            try:
                client.graph.delete(graph_id="story")
            except httpx.HTTPStatusError as error:
                if error.response.status_code == 409:
                    return False
                raise
            return True

        wait(retire)
        with self.assertRaises(httpx.HTTPStatusError):
            client.submit_activity(other, payload(3))


if __name__ == "__main__":
    unittest.main()
