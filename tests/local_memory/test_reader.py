from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from graphiti_core.nodes import EntityNode
from memory_local.reader import GraphReader


class LocalReads(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ops = SimpleNamespace(get_by_group_ids=AsyncMock(), get_by_uuids=AsyncMock())
        driver = SimpleNamespace(entity_node_ops=self.ops, entity_edge_ops=self.ops)
        self.reader = GraphReader(SimpleNamespace(driver=driver), None)
        self.registry = SimpleNamespace(get=AsyncMock(return_value=SimpleNamespace(group_id="owned")))

    async def test_cursor_and_attribute_projection(self):
        self.ops.get_by_group_ids.return_value = [
            EntityNode(name="甲", uuid=uid, group_id="owned", attributes={"alias": "乙"})
            for uid in ("0", "-1")]
        result = await self.reader.request(self.registry, "nodes", dict(graph_id="g", limit=1))
        self.assertEqual(result["next_cursor"], "0")
        node = result["data"][0]
        self.assertEqual((node["uuid_"], node["attributes"]), ("0", {"alias": "乙"}))
        self.assertNotIn("group_id", node)
        self.assertNotIn("name_embedding", node)
        self.ops.get_by_group_ids.return_value = []
        empty = await self.reader.request(self.registry, "nodes", dict(graph_id="g", limit=1, cursor="0"))
        self.assertEqual(empty, dict(data=[], next_cursor=None))
        self.assertEqual(self.ops.get_by_group_ids.await_args.kwargs["uuid_cursor"], "0")

    async def test_foreign_node_and_missing_graph_are_not_empty(self):
        self.ops.get_by_uuids.return_value = [EntityNode(name="乙", uuid="a", group_id="other")]
        with self.assertRaises(PermissionError):
            await self.reader.request(self.registry, "node", dict(graph_id="g", uuid="a"))
        self.registry.get.side_effect = KeyError("g")
        with self.assertRaises(KeyError):
            await self.reader.request(self.registry, "edges", dict(graph_id="g", limit=1))
        self.ops.get_by_group_ids.assert_not_called()

    async def test_failure_not_empty(self):
        self.ops.get_by_group_ids.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            await self.reader.request(self.registry, "nodes", dict(graph_id="g", limit=20))

    async def test_report_rerank_is_scoped_and_preserves_ids(self):
        nodes = [EntityNode(name=name, uuid=uid, group_id="owned")
                 for uid, name in (("1", "乙"), ("2", "甲"), ("3", "甲"))]
        rank = AsyncMock(return_value=[("甲 ", 0.9), ("乙 ", 0.2)])
        self.reader.graph.search = AsyncMock(return_value=SimpleNamespace(nodes=nodes))
        self.reader.graph.cross_encoder = SimpleNamespace(rank=rank)
        self.reader.embed = SimpleNamespace(vectors=lambda *_: [[1]])
        data = dict(graph_id="g", query="甲", scope="nodes", reranker="cross_encoder", limit=2)
        result = await self.reader.request(self.registry, "search", data)
        self.assertEqual([r["uuid_"] for r in result["nodes"]], ["2", "3"])
        rank.assert_awaited_once_with("甲", ["乙 ", "甲 "])
        self.assertEqual(self.reader.graph.search.await_args.kwargs["limit"], 4)
        nodes[0].group_id = "foreign"
        with self.assertRaises(PermissionError):
            await self.reader.request(self.registry, "search", data)
        self.assertEqual(rank.await_count, 1)

    async def test_report_rerank_cannot_quietly_use_rrf(self):
        nodes = [EntityNode(name="甲", uuid="1", group_id="owned")]
        self.reader.graph.search = AsyncMock(return_value=SimpleNamespace(nodes=nodes))
        self.reader.graph.cross_encoder = SimpleNamespace(rank=AsyncMock(return_value=[]))
        self.reader.embed = SimpleNamespace(vectors=lambda *_: [[1]])
        data = dict(graph_id="g", query="甲", scope="nodes", reranker="cross_encoder", limit=1)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            await self.reader.request(self.registry, "search", data)
        data["reranker"] = "rrf"
        self.assertEqual(len((await self.reader.request(self.registry, "search", data))["nodes"]), 1)
