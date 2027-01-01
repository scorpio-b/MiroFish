"""Graphiti sequential writer and read-only recovery of a committed episode."""
from datetime import datetime

from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_filters import SearchFilters

from .batches import sha


class GraphitiWriter:
    def __init__(self, graph, embed):
        self.graph = graph
        self.embed = embed

    async def extract(self, options, item):
        result = await self.graph.add_episode(
            name="mf_" + item["item_id"], episode_body=item["text"],
            reference_time=datetime.fromisoformat(item["instant"]), source=EpisodeType.text,
            source_description=(f"MiroFish {item['platform']} simulation activity"
                                if "run_id" in item else "MiroFish document"),
            **options)
        return dict(episode=result.episode.uuid, nodes=[n.uuid for n in result.nodes],
                    edges=[e.uuid for e in result.edges])

    async def verify(self, group, item):
        driver = self.graph.driver
        rows, _, _ = await driver.client.execute_query("""
            MATCH (e:Episodic {group_id:$scope, name:$name})
            OPTIONAL MATCH (e)-[:MENTIONS]->(n:Entity)
            RETURN e.uuid AS uid, collect(DISTINCT n.uuid) AS nodes,
                   count(DISTINCT CASE WHEN n.group_id=$scope AND size(n.name_embedding)=768
                              THEN n.uuid END) AS indexed
            """, scope=group, name="mf_" + item["item_id"], database_="neo4j")
        if len(rows) != 1:
            raise ValueError("Missing or ambiguous episode")
        uid, nodes, indexed = rows[0].values()
        events = await driver.episode_node_ops.get_by_uuids(driver, [uid], group)
        if len(events) != 1 or uid != item.get("episode_uuid", uid):
            raise ValueError("Receipt does not match source")
        event = events[0]
        if (sha(event.content) != item["digest"] or event.valid_at != datetime.fromisoformat(item["instant"])
                or indexed != len(nodes) or set(nodes) != set(item.get("nodes", nodes))):
            raise ValueError("Source time, content or mentions mismatch")
        ids = set(event.entity_edges)
        if ids != set(item.get("edges", ids)) or ("episode_uuid" not in item and not ids):
            raise ValueError("Cannot infer completion from raw input alone")
        edges = await driver.entity_edge_ops.get_by_uuids(driver, list(ids), group)
        if {edge.uuid for edge in edges} != ids:
            raise ValueError("Incomplete relation set")
        attributable = [e for e in edges if uid in e.episodes]
        if ids and not attributable:
            raise ValueError("No attributed relations")
        for edge in attributable:
            if not {edge.source_node_uuid, edge.target_node_uuid}.issubset(nodes):
                raise ValueError("Unscoped relation endpoint")
            result = await self.graph.search(
                edge.fact, scope="edges", group_ids=[group], reranker="rrf", limit=1,
                query_vector=self.embed.vectors([edge.fact], True)[0],
                search_filters=SearchFilters(edge_uuids=[edge.uuid]))
            if [(e.group_id, e.uuid) for e in result.edges] != [(group, edge.uuid)]:
                raise ValueError("Relation not searchable")
        return uid
