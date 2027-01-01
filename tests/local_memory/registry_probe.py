"""Exercise the B2 registry against a fresh loopback database, then restart it."""
import asyncio
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from neo4j import AsyncGraphDatabase

from isolated_neo import isolated_neo

from memory_local.registry import GraphRegistry
from memory_local.service import serve
sys.path.append(str(Path(__file__).resolve().parents[2] / "backend/app/utils"))
from local_memory import LocalMemoryClient
import httpx
import secrets


ONTOLOGY = {
    "entity_types": [
        {"name": "Keeper", "attributes": [{"name": "alias", "description": "别名"}]},
        {"name": "Prop"},
    ],
    "edge_types": [{
        "name": "SOLELY_HOLDS",
        "source_targets": [{"source": "Keeper", "target": "Prop"}],
        "attributes": [{"name": "place", "description": "交接地点"}],
    }],
    "custom": {"nested": ["保留扩展字段"]},
}


def record(kind, **details):
    print(kind, details, flush=True)


class RegistryProbe(unittest.TestCase):
    def test_local_ownership(self):
        with TemporaryDirectory(dir=Path.cwd(), prefix="b2-") as temp:
            with isolated_neo(Path(temp), record) as (uri, auth):
                original = asyncio.run(self.create(uri, auth))
            with isolated_neo(Path(temp), record) as (uri, auth):
                asyncio.run(self.reopen(uri, auth, original))

    async def create(self, uri, auth):
        async with AsyncGraphDatabase.driver(uri, auth=auth) as db:
            first = GraphRegistry(db, "project-a")
            second = GraphRegistry(db, "project-b")
            await first.initialize()
            with self.assertRaises(KeyError):
                await first.get("unknown")
            with self.assertRaises(KeyError):
                await second.set_ontology("unknown", ONTOLOGY)
            with self.assertRaises(ValueError):
                await first.create(" ", "无图")
            attempts = await asyncio.gather(*(first.create("story", "铜钥匙") for _ in range(4)))
            self.assertEqual(sum(created for _, created in attempts), 1)
            self.assertEqual(len({graph.group_id for graph, _ in attempts}), 1)
            graph = await first.get("story")
            self.assertIsNone(graph.ontology)
            with self.assertRaises(ValueError):
                await first.extraction_options("story")
            with self.assertRaises(PermissionError):
                await second.create("story", "铜钥匙")
            with self.assertRaises(PermissionError):
                await second.set_ontology("story", {"bad": True})
            with self.assertRaises(FileExistsError):
                await first.create("story", "另一部剧")
            other, _ = await second.create("other", "铜钥匙")
            self.assertNotEqual(graph.group_id, other.group_id)
            with self.assertRaises(ValueError):
                await first.set_ontology("story", {"bad": ("not a list",)})
            saved = await first.set_ontology("story", ONTOLOGY)
            self.assertEqual(saved.ontology, ONTOLOGY)
            self.assertEqual(saved.group_id, graph.group_id)
            # Concurrent incompatible definitions cannot both be acknowledged.
            results = await asyncio.gather(
                second.set_ontology("other", {"schema": 1}),
                second.set_ontology("other", {"schema": True}), return_exceptions=True)
            self.assertEqual(sum(isinstance(x, FileExistsError) for x in results), 1)
            winner = await second.get("other")
            self.assertIn(winner, results)
            with self.assertRaises(FileExistsError):
                await second.set_ontology("other", {"schema": 1.0})
            return saved

    async def reopen(self, uri, auth, original):
        async with AsyncGraphDatabase.driver(uri, auth=auth) as db:
            first = GraphRegistry(db, "project-a")
            await first.initialize()
            self.assertEqual(await first.get("story"), original)
            options = await first.extraction_options("story")
            self.assertEqual(options["group_id"], original.group_id)
            self.assertEqual(options["edge_type_map"], {("Keeper", "Prop"): ["SOLELY_HOLDS"]})
            self.assertIn("alias", options["entity_types"]["Keeper"].model_fields)
            self.assertIn("place", options["edge_types"]["SOLELY_HOLDS"].model_fields)
            with self.assertRaises(PermissionError):
                await GraphRegistry(db, "project-b").extraction_options("story")
            self.assertEqual(await first.create("story", "铜钥匙"), (original, False))
            self.assertEqual(await first.set_ontology("story", ONTOLOGY), original)
            with self.assertRaises(FileExistsError):
                await first.set_ontology("story", {"entity_types": []})
            with self.assertRaises(PermissionError):
                await first.get("other")
            self.assertEqual(await first.get("story"), original)
            rows, _, _ = await db.execute_query(
                "MATCH (g:MiroFishGraph) RETURN count(g) AS total, count(properties(g).group_id) AS leaked",
                database_="neo4j",
            )
            self.assertEqual(rows[0].data(), {"total": 2, "leaked": 0})
            token = secrets.token_urlsafe()
            async with serve(db, token) as port:
                await asyncio.to_thread(self.check_http, token, port)
            local = await first.get("api")
            await db.execute_query("""
                CREATE (a:Entity {group_id:$a})-[:RELATES_TO {group_id:$a}]->(:Entity {group_id:$a}),
                       (:Episodic {group_id:$a}), (:Entity {group_id:$other})
                """, a=local.group_id, other=original.group_id, database_="neo4j")
            with self.assertRaises(PermissionError):
                await GraphRegistry(db, "project-b").delete("api")
            await first.delete("api")
            await first.delete("api")
            with self.assertRaises(KeyError):
                await first.get("api")
            with self.assertRaises(FileExistsError):
                await first.create("api", "新图")
            rows, _, _ = await db.execute_query(
                "MATCH (n) WHERE n.group_id IS NOT NULL RETURN n.group_id AS scope", database_="neo4j")
            self.assertEqual([r["scope"] for r in rows], [original.group_id])

    def check_http(self, token, port):
        graph = LocalMemoryClient("project-a", port, token).graph
        self.assertEqual(graph.get("story").ontology, ONTOLOGY)
        self.assertFalse(hasattr(graph.get("story"), "group_id"))
        for project, key, expected in (("project-b", token, 403), ("project-a", "bad", 401)):
            with self.assertRaises(httpx.HTTPStatusError) as error:
                LocalMemoryClient(project, port, key).graph.get("story")
            self.assertEqual(error.exception.response.status_code, expected)
        self.assertTrue(graph.create(graph_id="api", name="新图").created)
        self.assertFalse(graph.create(graph_id="api", name="新图").created)
        with self.assertRaises(httpx.HTTPStatusError) as error:
            graph.set_ontology("api", {"entity_types": []})
        self.assertEqual(error.exception.response.status_code, 400)
        self.assertIsNone(graph.get("api").ontology)
        self.assertEqual(graph.set_ontology("api", ONTOLOGY).ontology, ONTOLOGY)
        with self.assertRaises(httpx.HTTPStatusError) as error:
            graph.set_ontology("api", dict(ONTOLOGY, custom=None))
        self.assertEqual(error.exception.response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
