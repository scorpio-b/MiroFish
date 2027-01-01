"""Durable initial ingestion, one immutable operation per newly built graph."""
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
from uuid import uuid4

from .registry import GraphRegistry


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def page(rows, key, cursor, limit):
    return {key: rows[:limit], "next_cursor": cursor + limit if len(rows) > limit else None}


def summary(batch):
    count = batch["chunk_count"]
    done = batch["completed"]
    return dict(batch_id=batch["batch_id"], status=batch["status"],
                metadata=dict(graph_id=batch["graph_id"], chunk_count=count,
                              mirofish_operation_id=batch["operation_id"]),
                progress=dict(succeeded_items=done, percent_complete=100 * done / count))


def items_for(batch, items):
    if not 1 <= len(items) <= 350:
        raise ValueError("Invalid chunk count")
    rows = []
    for item in items:
        text, index = item["data"], item["chunk_index"]
        if (not isinstance(text, str) or not 0 < len(text) <= 10000 or "\0" in text
                or type(index) is not int or not 0 <= index < batch["chunk_count"]
                or item["chunk_sha256"] != sha(text) or item["graph_id"] != batch["graph_id"]
                or item["mirofish_operation_id"] != batch["operation_id"]):
            raise ValueError("Input does not match batch")
        dated = item.get("reference_time")
        if dated is None:
            instant = datetime.fromisoformat(batch["registered"]) + timedelta(microseconds=index)
        else:
            instant = datetime.fromisoformat(dated)
            if instant.tzinfo is None:
                raise ValueError("Missing time zone")
        rows.append(dict(item_id=f"{batch['batch_id']}_{index}", sequence_index=index,
                         text=text, digest=sha(text), dated=dated is not None,
                         instant=instant.astimezone(timezone.utc).isoformat(timespec="microseconds")))
    if len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate chunk index")
    return rows


class Journal:
    def __init__(self, registry):
        self.registry = registry

    async def query(self, cypher, **params):
        rows, _, _ = await self.registry.client.execute_query(
            cypher, project=self.registry.project_id, database_="neo4j", **params)
        return [row.data() for row in rows]

    async def create(self, metadata):
        graph_id = metadata["graph_id"]
        await self.registry.extraction_options(graph_id)
        count, op = metadata["chunk_count"], metadata["mirofish_operation_id"]
        if type(count) is not int or not 1 <= count <= 50000 or not op:
            raise ValueError("Invalid batch")
        rows = await self.query("""
            MATCH (g:MiroFishGraph {graph_id:$graph, project_id:$project})
            MERGE (b:MiroFishBatch {graph_id:$graph})
            ON CREATE SET b.batch_id=$uid, b.operation_id=$op, b.project_id=$project,
                b.chunk_count=$count, b.registered=$now, b.status='draft', b.completed=0
            RETURN properties(b) AS batch
            """, graph=graph_id, op=op, count=count, uid=uuid4().hex,
            now=datetime.now(timezone.utc).isoformat())
        if not rows:
            raise KeyError(graph_id)
        batch = rows[0]["batch"]
        if (batch["project_id"], batch["operation_id"], batch["chunk_count"]) != (
                self.registry.project_id, op, count):
            raise FileExistsError("Different initial build; use a new graph")
        return summary(batch)

    async def get(self, uid):
        rows = await self.query("""
            MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
            RETURN properties(b) AS batch
            """, uid=uid)
        if not rows:
            raise KeyError(uid)
        return rows[0]["batch"]

    async def list_page(self, uid, cursor, limit):
        cursor = 0 if cursor is None else cursor
        if type(cursor) is not int or cursor < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid page")
        if uid is None:
            rows = await self.query("""
                MATCH (b:MiroFishBatch {project_id:$project})
                RETURN properties(b) AS batch ORDER BY b.batch_id SKIP $offset LIMIT $size
                """, offset=cursor, size=limit+1)
            return page([summary(row["batch"]) for row in rows], "batches", cursor, limit)
        await self.get(uid)
        rows = await self.query("""
            MATCH (i:MiroFishChunk {batch_id:$uid, project_id:$project})
            RETURN i.item_id AS item_id, i.sequence_index AS sequence_index, i.digest AS chunk_sha256,
                   i.instant AS reference_time, i.status AS status, i.episode_uuid AS episode_uuid,
                   i.episode_uuid AS source_uuid, i.error AS error
            ORDER BY i.sequence_index SKIP $offset LIMIT $size
            """, uid=uid, offset=cursor, size=limit+1)
        return page(rows, "items", cursor, limit)

    async def add(self, batch, items):
        rows = items_for(batch, items)

        async def write(tx):
            result = await tx.run("""
                MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
                SET b.write_seq=coalesce(b.write_seq,0)+1
                WITH b UNWIND $items AS row
                MERGE (i:MiroFishChunk {item_id:row.item_id})
                ON CREATE SET i += row, i.batch_id=b.batch_id, i.project_id=$project,
                              i.status='pending', i.created_by=$nonce
                RETURN i.item_id AS item_id, i.sequence_index AS sequence_index,
                       i.status AS status, i.episode_uuid AS episode_uuid,
                       i.digest=row.digest AND i.instant=row.instant AND i.dated=row.dated
                       AND (b.status='draft' OR i.created_by<>$nonce) AS consistent
                ORDER BY sequence_index
                """, uid=batch["batch_id"], project=self.registry.project_id,
                items=rows, nonce=uuid4().hex)
            data = await result.data()
            if len(data) != len(rows) or not all(row.pop("consistent") for row in data):
                raise FileExistsError("Batch input changed")
            return data

        async with self.registry.client.session(database="neo4j") as session:
            return await session.execute_write(write)

    async def queue(self, batch):
        uid = batch["batch_id"]
        if batch["status"] == "draft":
            rows = await self.query("""
                MATCH (i:MiroFishChunk {batch_id:$uid, project_id:$project})
                RETURN i.text AS text, i.instant AS instant, i.dated AS dated ORDER BY i.sequence_index
                """, uid=uid)
            if len(rows) != batch["chunk_count"]:
                raise ValueError("Incomplete draft")
            instants = [r["instant"] for r in rows]
            digest = sha("\0".join(r["text"] for r in rows))
            if (instants != sorted(instants) or len({r["dated"] for r in rows}) != 1
                    or sha(f"{batch['graph_id']}:{digest}") != batch["operation_id"]):
                raise FileExistsError("Batch order or operation mismatch")
            await self.query("""
                MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
                SET b.status=CASE WHEN b.status='draft' THEN 'queued' ELSE b.status END
                """, uid=uid)
        return await self.get(uid)


class Batches:
    """Single worker per active batch; the durable claim also guards a lost reply."""
    def __init__(self, client, writer):
        self.client = client
        self.writer = writer
        self.tasks = {}

    async def start(self):
        for label, key in (("MiroFishBatch", "graph_id"), ("MiroFishBatch", "batch_id"),
                           ("MiroFishChunk", "item_id")):
            await self.client.execute_query(
                f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE",
                database_="neo4j")
        rows, _, _ = await self.client.execute_query("""
            MATCH (b:MiroFishBatch) WHERE b.status IN ['queued','processing']
            RETURN b.project_id AS project, b.batch_id AS uid
            """, database_="neo4j")
        for row in rows:
            self.schedule(Journal(GraphRegistry(self.client, row["project"])), row["uid"])

    async def close(self):
        if self.tasks:
            finished, _ = await asyncio.wait(tuple(self.tasks.values()))
            for task in finished:
                if not task.cancelled():
                    task.result()

    def schedule(self, journal, uid):
        if uid not in self.tasks:
            task = asyncio.create_task(self.run(journal, uid))
            self.tasks[uid] = task
            task.add_done_callback(lambda done: self.tasks.pop(uid, None))

    async def request(self, registry, action, data):
        journal = Journal(registry)
        if action == "create":
            return await journal.create(data["metadata"])
        if action in ("list", "list_items"):
            uid = data["batch_id"] if action == "list_items" else None
            if action == "list_items" and not uid:
                raise ValueError("Missing batch")
            return await journal.list_page(uid, data.get("cursor"), data["limit"])
        uid = data["batch_id"]
        batch = await journal.get(uid)
        if action == "add":
            return await journal.add(batch, data["items"])
        if action == "process":
            batch = await journal.queue(batch)
            if batch["status"] in ("queued", "processing"):
                self.schedule(journal, uid)
        elif action != "get":
            raise KeyError(action)
        return summary(batch)

    async def run(self, journal, uid):
        try:
            while await self.step(journal, uid):
                pass
        except Exception:
            # A failed readback cannot authorize a new model call.
            await journal.query("""
                MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
                WHERE b.status IN ['queued','processing']
                MATCH (i:MiroFishChunk {item_id:b.batch_id+'_'+toString(b.completed)})
                SET b.status='partial', i.error='verification_required'
                """, uid=uid)

    async def step(self, journal, uid):
        batch = await journal.get(uid)
        if batch["status"] not in ("queued", "processing"):
            return False
        opts = await journal.registry.extraction_options(batch["graph_id"])
        key = f"{uid}_{batch['completed']}"
        nonce = uuid4().hex
        rows = await journal.query("""
            MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
            MATCH (i:MiroFishChunk {item_id:$key, batch_id:$uid})
            SET i.claim=coalesce(i.claim,$nonce), b.status='processing',
                i.status=CASE WHEN i.status='pending' THEN 'claimed' ELSE i.status END
            RETURN properties(i) AS item
            """, uid=uid, key=key, nonce=nonce)
        item = rows[0]["item"]
        if item["claim"] == nonce:
            receipt = await self.writer.extract(opts, item)
            await journal.query("""
                MATCH (i:MiroFishChunk {item_id:$key, project_id:$project, claim:$nonce})
                SET i.status='extracted', i.episode_uuid=$episode, i.nodes=$nodes, i.edges=$edges
                """, key=key, nonce=nonce, **receipt)
            item.update(episode_uuid=receipt["episode"], nodes=receipt["nodes"], edges=receipt["edges"])
        # After a crash, only read from the graph. An empty raw episode is not a receipt.
        episode = await self.writer.verify(opts["group_id"], item)
        rows = await journal.query("""
            MATCH (b:MiroFishBatch {batch_id:$uid, project_id:$project})
            MATCH (i:MiroFishChunk {item_id:$key, batch_id:$uid})
            WHERE b.completed=i.sequence_index AND i.status<>'succeeded'
            SET i.episode_uuid=$episode, i.status='succeeded', b.completed=b.completed+1
            SET b.status=CASE WHEN b.completed=b.chunk_count THEN 'succeeded' ELSE 'processing' END
            RETURN b.status AS status
            """, uid=uid, key=key, episode=episode)
        return bool(rows and rows[0]["status"] == "processing")
