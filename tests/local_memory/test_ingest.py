from datetime import datetime
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import AsyncMock

from memory_local.batches import items_for, sha
from memory_local.ingest import GraphitiWriter


class InputTests(unittest.TestCase):
    def setUp(self):
        self.batch = dict(chunk_count=2, graph_id="a", batch_id="b", operation_id="op",
                          registered="2026-02-01T00:00:00+00:00")
        self.chunk = dict(chunk_index=0, chunk_sha256=sha("甲"), data="甲",
                          graph_id="a", mirofish_operation_id="op")

    def test_undated_order_is_stable_across_reopen(self):
        rows = items_for(self.batch, [self.chunk, dict(self.chunk, chunk_index=1)])
        self.assertLess(rows[0]["instant"], rows[1]["instant"])
        self.assertEqual(rows[:1], items_for(self.batch, [self.chunk]))

    def test_explicit_event_times_have_one_utc_representation(self):
        row = items_for(self.batch, [dict(self.chunk, reference_time="2026-02-01T08:00:00+08:00")])[0]
        self.assertEqual(row["instant"], "2026-02-01T00:00:00.000000+00:00")
        self.assertTrue(row["dated"])

    def test_bad_input_before_mutation(self):
        for update in (dict(chunk_sha256="wrong"), dict(chunk_index=2), dict(chunk_index=True),
                       dict(reference_time="2026-02-01"), dict(graph_id="b"),
                       dict(mirofish_operation_id="other")):
            with self.subTest(update=update), self.assertRaises(ValueError):
                items_for(self.batch, [dict(self.chunk, **update)])
        with self.assertRaises(ValueError):
            items_for(self.batch, [self.chunk, self.chunk])


class ReadbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.item = dict(item_id="b_0", instant="2026-02-01T00:00:00+00:00", digest=sha("铜印"))
        self.event = Obj(valid_at=datetime.fromisoformat(self.item["instant"]), content="铜印",
                         entity_edges=["e"])
        self.edge = Obj(uuid="e", group_id="a", episodes=["s"], fact="持有",
                        source_node_uuid="p", target_node_uuid="x")
        self.rows = [dict(uid="s", nodes=["p", "x"], indexed=2)]
        driver = Obj(client=Obj(execute_query=AsyncMock(return_value=(self.rows, None, None))),
                     episode_node_ops=Obj(get_by_uuids=AsyncMock(return_value=[self.event])),
                     entity_edge_ops=Obj(get_by_uuids=AsyncMock(return_value=[self.edge])))
        self.graph = Obj(driver=driver, search=AsyncMock(return_value=Obj(edges=[self.edge])))
        self.writer = GraphitiWriter(self.graph, Obj(vectors=lambda *_: [[1]]))

    async def test_missing_ack_recovered_by_attributed_searchable_relation(self):
        self.assertEqual(await self.writer.verify("a", self.item), "s")
        self.assertEqual(self.graph.search.await_args.kwargs["group_ids"], ["a"])

    async def test_raw_only_requires_explicit_zero_receipt(self):
        self.rows[0].update(nodes=[], indexed=0)
        self.event.entity_edges = []
        self.graph.driver.entity_edge_ops.get_by_uuids.return_value = []
        with self.assertRaises(ValueError):
            await self.writer.verify("a", self.item)
        self.item.update(episode_uuid="s", nodes=[], edges=[])
        self.assertEqual(await self.writer.verify("a", self.item), "s")

    async def test_receipt_conflicts(self):
        for changed in (dict(instant="2026-02-02T00:00:00+00:00"), dict(digest="wrong"),
                        dict(episode_uuid="other"), dict(nodes=["x"]), dict(edges=[])):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                await self.writer.verify("a", dict(self.item, **changed))

    async def test_missing_or_foreign_retrieval(self):
        for hits in ([], [Obj(group_id="b", uuid="e")], [Obj(group_id="a", uuid="other")]):
            self.graph.search.return_value = Obj(edges=hits)
            with self.assertRaises(ValueError):
                await self.writer.verify("a", self.item)

    async def test_foreign_source_or_missing_endpoint(self):
        self.edge.episodes = ["other"]
        with self.assertRaises(ValueError):
            await self.writer.verify("a", self.item)
        self.edge.episodes = ["s"]
        self.rows[0].update(nodes=["p"], indexed=1)
        with self.assertRaises(ValueError):
            await self.writer.verify("a", self.item)
