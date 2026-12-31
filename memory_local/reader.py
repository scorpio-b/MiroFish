"""Graphiti reads restricted to one server-resolved group, never a caller-supplied scope."""
NODE_FIELDS = {"uuid", "name", "labels", "summary", "attributes", "created_at"}
EDGE_FIELDS = {"uuid", "name", "fact", "attributes", "episodes", "created_at",
               "source_node_uuid", "target_node_uuid", "valid_at", "invalid_at", "expired_at"}


def public_record(record, group, fields):
    if record.group_id != group:
        raise PermissionError("Foreign graph record")
    data = record.model_dump(mode="json", include=fields)
    data["uuid_"] = data.pop("uuid")
    return data


class GraphReader:
    def __init__(self, graph, embed):
        self.graph = graph
        self.embed = embed

    async def request(self, registry, action, data):
        group = (await registry.get(data["graph_id"])).group_id
        driver = self.graph.driver
        if action == "search":
            return await self.search(group, data)
        if action == "node":
            uid = data["uuid"]
            nodes = await driver.entity_node_ops.get_by_uuids(driver, [uid], group)
            if not nodes:
                return None
            if len(nodes) != 1 or nodes[0].uuid != uid:
                raise ValueError("Ambiguous node")
            return public_record(nodes[0], group, NODE_FIELDS)

        operations, fields = {
            "nodes": (driver.entity_node_ops, NODE_FIELDS),
            "edges": (driver.entity_edge_ops, EDGE_FIELDS),
        }[action]
        limit, cursor = data["limit"], data.get("cursor")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid page size")
        if cursor is not None and (not isinstance(cursor, str) or not cursor):
            raise ValueError("Invalid cursor")
        rows = await operations.get_by_group_ids(driver, [group], limit=limit + 1, uuid_cursor=cursor)
        return dict(data=[public_record(row, group, fields) for row in rows[:limit]],
                    next_cursor=rows[limit - 1].uuid if len(rows) > limit else None)

    async def search(self, group, data):
        scope, query, limit = data["scope"], data["query"], data["limit"]
        rerank = data["reranker"] == "cross_encoder"
        if scope not in ("nodes", "edges") or (not rerank and data["reranker"] != "rrf"):
            raise ValueError("Unsupported search")
        if not query.strip() or type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("Invalid search parameters")
        result = await self.graph.search(
            query, group_ids=[group], scope=scope, limit=limit * 2 if rerank else limit, reranker="rrf",
            query_vector=self.embed.vectors([query], True)[0])
        fields = NODE_FIELDS if scope == "nodes" else EDGE_FIELDS
        rows = [public_record(row, group, fields) for row in getattr(result, scope)]
        if rerank:
            rows = await rank_preserving_ids(self.graph.cross_encoder, query, rows,
                                             lambda row: row["fact"] if scope == "edges" else
                                             row["name"] + " " + (row.get("summary") or ""))
        return {scope: rows[:limit]}


async def rank_preserving_ids(ranker, query, items, text_for):
    """Score identical text once and expand all original identities before Top-K."""
    groups = {}
    for item in items:
        groups.setdefault(text_for(item), []).append(item)
    if not groups:
        return []
    scores = await ranker.rank(query, list(groups))
    if sorted(text for text, _ in scores) != sorted(groups):
        raise RuntimeError("Incomplete reranking")
    return [item for text, _ in scores for item in groups[text]]
