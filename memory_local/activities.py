"""A per-graph FIFO of immutable OASIS activity groups, separate from source batches."""
import asyncio
from datetime import datetime, timezone
import json
import logging
from uuid import uuid4

from pydantic import ValidationError

from .batches import Journal, sha
from .registry import GraphRegistry


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def validation_fields(error):
    """Keep schema diagnostics, never provider payloads or free-form input values."""
    if not isinstance(error, ValidationError):
        return None
    fields = {"duplicate_facts", "contradicted_facts", "entity_resolutions",
              "extracted_entities", "edges", "episode_indices", "name", "id"}
    return encode([{"field": next((k for k in e["loc"] if k in fields), "other"),
                    "kind": e["type"]} for e in error.errors(include_input=False, include_context=False)[:8]])


def activity_item(project, scope, payload):
    meta = payload["metadata"]
    first, count = meta["first"], meta["activity_count"]
    if (meta["platform"] not in ("twitter", "reddit") or type(first) is not int or first < 0
            or type(count) is not int or not 1 <= count <= 5 or not payload["text"].strip()
            or len(payload["text"]) > 9500 or meta["last_round"] < meta["first_round"]):
        raise ValueError("Invalid activity group")
    instant = datetime.fromisoformat(payload["instant"])
    if not instant.tzinfo:
        raise ValueError("Missing activity timezone")
    # A changed end position at the same start is a conflict, not a new occurrence.
    uid = sha(encode([project, scope["graph_id"], scope["simulation_id"], scope["run_id"],
                      meta["platform"], first]))
    return dict(**scope, **{k: meta[k] for k in ("platform", "first", "activity_count", "first_round", "last_round")},
                item_id=uid, fingerprint=sha(encode(payload)), metadata=encode(meta),
                text=payload["text"], digest=sha(payload["text"]),
                instant=instant.astimezone(timezone.utc).isoformat(timespec="microseconds"))


class Activities:
    def __init__(self, db, writer):
        self.db, self.writer = db, writer
        self.workers = {}
        self.dirty = set()

    async def start(self):
        await self.db.execute_query("""
            CREATE CONSTRAINT IF NOT EXISTS FOR (a:MiroFishActivity) REQUIRE a.item_id IS UNIQUE
            """, database_="neo4j")
        rows, _, _ = await self.db.execute_query("""
            MATCH (a:MiroFishActivity) WHERE a.status IN ['queued','claimed','extracted']
            RETURN DISTINCT a.project_id AS project, a.graph_id AS graph
            """, database_="neo4j")
        for row in rows:
            self.schedule(GraphRegistry(self.db, row["project"]), row["graph"])

    async def close(self):
        if self.workers:
            await asyncio.gather(*tuple(self.workers.values()), return_exceptions=True)

    async def request(self, registry, action, data):
        keys = ("graph_id",) if action == "integrity" else ("graph_id", "simulation_id", "run_id")
        scope = {key: data[key] for key in keys}
        if not all(isinstance(v, str) and v.strip() for v in scope.values()):
            raise ValueError("Missing activity identity")
        graph = scope["graph_id"]
        binding = await registry.get(graph)
        journal = Journal(registry)
        if action == "integrity":
            # Reports can read the entire graph. An unresolved write in another
            # run on this graph or a missing source can also affect the result.
            [result] = await journal.query("""
                MATCH (a:MiroFishActivity {project_id:$project, graph_id:$graph})
                OPTIONAL MATCH (e:Episodic {group_id:$group, uuid:a.episode_uuid})
                RETURN count(a)=count(DISTINCT CASE WHEN a.status='verified'
                    AND e.name='mf_'+a.item_id AND e.content=a.text THEN e.uuid END) AS complete
                """, graph=graph, group=binding.group_id)
            return result
        if action == "list":
            return await journal.query("""
                MATCH (a:MiroFishActivity {project_id:$project, graph_id:$graph_id,
                       simulation_id:$simulation_id, run_id:$run_id})
                RETURN a.item_id AS item_id, a.platform AS platform, a.first AS first,
                       a.activity_count AS count, a.fingerprint AS fingerprint,
                       a.status AS status, a.episode_uuid AS episode,
                       a.failure_stage AS failure_stage, a.failure_type AS failure_type
                ORDER BY platform, first
                """, **scope)
        if action != "submit":
            raise KeyError(action)
        item = activity_item(registry.project_id, scope, data["payload"])
        rows = await journal.query("""
            MATCH (g:MiroFishGraph {graph_id:$graph, project_id:$project})
            MATCH (:MiroFishBatch {graph_id:$graph, project_id:$project, status:'succeeded'})
            WHERE g.scope_id IS NOT NULL
            SET g.next_activity=coalesce(g.next_activity,0)+1
            MERGE (a:MiroFishActivity {item_id:$item.item_id})
            ON CREATE SET a += $item, a.project_id=$project, a.seq=g.next_activity, a.status='queued'
            RETURN a.item_id AS item_id, a.status AS status, a.fingerprint AS fingerprint
            """, item=item, graph=graph)
        if not rows or rows[0]["fingerprint"] != item["fingerprint"]:
            raise FileExistsError("Source graph not ready or activity content changed")
        if rows[0]["status"] != "verified":
            # A retry of a claimed item never authorizes a second extraction.
            self.schedule(registry, graph)
        return rows[0]

    def schedule(self, registry, graph):
        self.dirty.add(graph)
        if graph not in self.workers:
            self.workers[graph] = asyncio.create_task(self.drain(Journal(registry), graph))

    async def drain(self, journal, graph):
        try:
            while True:
                self.dirty.discard(graph)
                rows = await journal.query("""
                    MATCH (a:MiroFishActivity {graph_id:$graph, project_id:$project})
                    WHERE a.status <> 'verified'
                    RETURN a.item_id AS uid ORDER BY a.seq LIMIT 1
                    """, graph=graph)
                if not rows:
                    if graph in self.dirty:
                        continue
                    return
                uid = rows[0]["uid"]
                try:
                    await self.materialize(journal, graph, uid)
                except Exception as error:
                    # Keep the first failure: a later read-back can only see a missing episode.
                    detail = validation_fields(error)
                    if detail:
                        logging.getLogger(__name__).warning("Activity %s validation: %s", uid, detail)
                    await journal.query("""
                        MATCH (a:MiroFishActivity {item_id:$uid, project_id:$project})
                        WHERE a.status <> 'verified'
                        SET a.failure_stage=coalesce(a.failure_stage, a.status),
                            a.failure_fields=coalesce(a.failure_fields, $detail),
                            a.failure_type=coalesce(a.failure_type, $kind), a.status='review'
                        """, uid=uid, kind=type(error).__name__, detail=detail)
                    return
        finally:
            self.workers.pop(graph, None)

    async def materialize(self, journal, graph, uid):
        options = await journal.registry.extraction_options(graph)
        nonce = uuid4().hex
        [row] = await journal.query("""
            MATCH (a:MiroFishActivity {item_id:$uid, project_id:$project, graph_id:$graph})
            SET a.claim_version=coalesce(a.claim_version,0)+1
            WITH a
            WHERE a.status IN ['queued','claimed','extracted','review']
            // Never turn a read-back or an ambiguous claim into a paid retry.
            FOREACH (_ IN CASE WHEN a.status='queued' AND a.claim IS NULL AND a.episode_uuid IS NULL
                          THEN [1] ELSE [] END |
                SET a.claim=$nonce, a.status='claimed')
            RETURN properties(a) AS item
            """, uid=uid, graph=graph, nonce=nonce)
        item = row["item"]
        if item.get("claim") == nonce:
            receipt = await self.writer.extract(options, item)
            await journal.query("""
                MATCH (a:MiroFishActivity {item_id:$uid, project_id:$project, claim:$nonce})
                SET a.status='extracted', a.episode_uuid=$episode, a.nodes=$nodes, a.edges=$edges
                """, uid=uid, nonce=nonce, **receipt)
            item.update(episode_uuid=receipt["episode"], nodes=receipt["nodes"], edges=receipt["edges"])
        episode = await self.writer.verify(options["group_id"], item)
        await journal.query("""
            MATCH (a:MiroFishActivity {item_id:$uid, project_id:$project})
            SET a.status='verified', a.episode_uuid=$episode
            """, uid=uid, episode=episode)
