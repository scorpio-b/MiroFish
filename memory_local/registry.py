"""Local graph ownership. The service supplies the authorized project, not the browser."""
from dataclasses import dataclass
import json
from uuid import uuid4

from neo4j import AsyncDriver


@dataclass(frozen=True)
class LocalGraph:
    graph_id: str
    name: str
    group_id: str
    ontology: dict | None


class GraphRegistry:
    """One project in the dedicated Neo4j. Metadata never has a Graphiti label or group_id."""

    def __init__(self, client: AsyncDriver, project_id: str):
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("Missing project ID")
        self.client = client
        self.project_id = project_id

    async def initialize(self):
        for key in ("graph_id", "scope_id"):
            await self.client.execute_query(
                f"CREATE CONSTRAINT IF NOT EXISTS FOR (g:MiroFishGraph) REQUIRE g.{key} IS UNIQUE",
                database_="neo4j",
            )

    async def _resolve(self, query: str, graph_id: str, **params) -> LocalGraph:
        if not isinstance(graph_id, str) or not graph_id.strip():
            raise ValueError("Missing graph ID")
        rows, _, _ = await self.client.execute_query(
            query + """
            WITH properties(g) AS data
            RETURN data.project_id = $project AS owned,
                   CASE WHEN data.project_id = $project THEN data END AS metadata
            """,
            graph_id=graph_id, project=self.project_id, database_="neo4j", **params,
        )
        if not rows:
            raise KeyError(graph_id)
        if len(rows) != 1 or not rows[0]["owned"]:
            raise PermissionError("Graph not owned by this project")
        data = rows[0]["metadata"]
        if data.get("deleted"):
            if "scope" in params:
                raise FileExistsError("Graph ID retired")
            raise KeyError(graph_id)
        if not data["scope_id"]:
            raise ValueError("Missing local graph scope")
        ontology = data.get("ontology_json")
        return LocalGraph(graph_id, data["name"], data["scope_id"],
                          json.loads(ontology) if ontology is not None else None)

    async def create(self, graph_id: str, name: str) -> tuple[LocalGraph, bool]:
        """Return (binding, created). Lost replies resolve to the same internal scope."""
        scope = "mf_" + uuid4().hex
        graph = await self._resolve("""
            MERGE (g:MiroFishGraph {graph_id: $graph_id})
            ON CREATE SET g.project_id = $project, g.scope_id = $scope, g.name = $name
            """, graph_id, scope=scope, name=name)
        if graph.name != name:
            raise FileExistsError("Graph ID already registered with a different name")
        return graph, graph.group_id == scope

    async def get(self, graph_id: str) -> LocalGraph:
        return await self._resolve("MATCH (g:MiroFishGraph {graph_id: $graph_id})", graph_id)

    async def extraction_options(self, graph_id: str) -> dict:
        """Bind the internal group and extraction types to the same persisted graph."""
        from .ontology import extraction_schema

        graph = await self.get(graph_id)
        return {"group_id": graph.group_id, **extraction_schema(graph.ontology)}

    async def set_ontology(self, graph_id: str, ontology: dict) -> LocalGraph:
        """Freeze the whole JSON document once. Storage does not imply extraction support."""
        if not isinstance(ontology, dict):
            raise ValueError("Expected an ontology object")
        encoded = json.dumps(ontology, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if json.loads(encoded) != ontology:
            raise ValueError("Expected lossless JSON")
        graph = await self._resolve("""
            MATCH (g:MiroFishGraph {graph_id: $graph_id})
            FOREACH (_ IN CASE WHEN g.project_id = $project AND g.scope_id IS NOT NULL THEN [1] ELSE [] END |
                SET g.ontology_json = coalesce(g.ontology_json, $ontology))
            """, graph_id, ontology=encoded)
        # Python compares True == 1, but those are different JSON field values.
        if json.dumps(graph.ontology, sort_keys=True, ensure_ascii=False) != encoded:
            raise FileExistsError("Ontology already frozen for this graph")
        return graph

    async def delete(self, graph_id: str):
        """Atomically retire the ID, including when the create or delete reply was lost."""
        if not isinstance(graph_id, str) or not graph_id.strip():
            raise ValueError("Missing graph ID")

        async def retire(tx):
            result = await tx.run("""
                MERGE (g:MiroFishGraph {graph_id:$id})
                ON CREATE SET g.project_id=$project
                WITH g OPTIONAL MATCH (b:MiroFishBatch {graph_id:$id})
                RETURN g.project_id AS owner, g.scope_id AS scope, b.batch_id AS batch,
                       b.status AS status
                """, id=graph_id, project=self.project_id)
            row = await result.single(strict=True)
            if row["owner"] != self.project_id:
                raise PermissionError("Foreign graph")
            if row["status"] in ("queued", "processing"):
                raise FileExistsError("Batch still active")
            pending = await tx.run("""
                MATCH (a:MiroFishActivity {graph_id:$id, project_id:$project})
                WHERE a.status <> 'verified' RETURN a.status AS status ORDER BY a.seq LIMIT 1
                """, id=graph_id, project=self.project_id)
            head = await pending.single()
            if head and head["status"] != "review":
                raise FileExistsError("Activities still active")
            await tx.run("MATCH (a:MiroFishActivity {graph_id:$id, project_id:$project}) DELETE a",
                         id=graph_id, project=self.project_id)
            if row["scope"]:
                # Never detach a foreign endpoint if a damaged graph has a cross-group link.
                links = await tx.run("""
                    MATCH (n {group_id:$scope})--(other)
                    WHERE other.group_id IS NULL OR other.group_id<>$scope
                    RETURN 1 LIMIT 1
                    """, scope=row["scope"])
                if await links.single():
                    raise ValueError("Cross-group relationship")
                await tx.run("MATCH (n {group_id:$scope}) DETACH DELETE n", scope=row["scope"])
            if row["batch"]:
                await tx.run("MATCH (i:MiroFishChunk {batch_id:$uid}) DELETE i", uid=row["batch"])
                await tx.run("MATCH (b:MiroFishBatch {batch_id:$uid}) DELETE b", uid=row["batch"])
            await tx.run("""
                MATCH (g:MiroFishGraph {graph_id:$id})
                SET g = {graph_id:$id, project_id:$project, deleted:true}
                """, id=graph_id, project=self.project_id)

        async with self.client.session(database="neo4j") as session:
            await session.execute_write(retire)
        return {"graph_id": graph_id, "deleted": True}
