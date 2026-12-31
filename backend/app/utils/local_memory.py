"""Internal local-memory transport. Never take an endpoint or token from a browser."""
from types import SimpleNamespace
from uuid import uuid4

import httpx


class LocalMemoryClient:
    """Project-bound adapter for the local HTTP service."""

    backend = "local"
    def __init__(self, project_id: str, port: int, token: str):
        if not project_id or not isinstance(port, int) or not 1 <= port <= 65535 or not token:
            raise ValueError("Missing local memory configuration")
        self._project = project_id
        self._url = f"http://127.0.0.1:{port}/v1/"
        self._token = token
        self.graph = LocalGraphs(self._request)
        self.batch = LocalBatches(self._request)

    @property
    def project_id(self):
        return self._project

    def ready(self):
        return self._request("graph/ready") == {"ready": True}

    def submit_activity(self, scope, payload):
        return self._request("activity/submit", **scope, payload=payload)

    def list_activities(self, scope):
        return self._request("activity/list", **scope)

    def check_activity_graph(self, scope):
        result = self._request("activity/integrity", **scope)
        return isinstance(result, dict) and result.get("complete") is True

    def _request(self, route, **body):
        # A native search may keep computing after the HTTP reader disconnects.
        # Spend the old three 20 s read windows once instead of queuing duplicates.
        search = route == "read/search"
        try:
            response = httpx.post(
                self._url + route, json=dict(body, project_id=self._project),
                headers={"Authorization": "Bearer " + self._token},
                timeout=httpx.Timeout(20, read=60) if search else 20,
                trust_env=False, follow_redirects=False,
            )
        except httpx.ReadTimeout as exc:
            if not search:
                raise
            raise httpx.RequestError("Local graph search exceeded its read budget") from exc
        response.raise_for_status()
        return response.json()


class LocalPages:
    """Match the two raw response fields consumed by the existing paging helper."""
    def __init__(self, request, scope):
        self._request = request
        self._scope = scope
        self.with_raw_response = self

    def get_by_graph_id(self, graph_id, *, limit, cursor=None):
        page = self._request("read/" + self._scope, graph_id=graph_id, limit=limit, cursor=cursor)
        cursor = page["next_cursor"]
        return SimpleNamespace(data=[SimpleNamespace(**row) for row in page["data"]],
                               headers={"zep-next-cursor": cursor} if cursor is not None else {})


class LocalGraphs:
    def __init__(self, request):
        self.request = request
        self.node = LocalPages(request, "nodes")
        self.edge = LocalPages(request, "edges")
        self._scope = None
        self.run_id = uuid4().hex
        self._offsets = {"twitter": 0, "reddit": 0}

    def add(self, *, graph_id, data, created_at, metadata, type, source_description):
        """One official simulation updater owns one local run, including both platforms."""
        simulation = metadata["simulation_id"]
        if self._scope is None:
            self._scope = dict(graph_id=graph_id, simulation_id=simulation, run_id=self.run_id)
        if graph_id != self._scope["graph_id"] or simulation != self._scope["simulation_id"]:
            raise ValueError("Local activity owner changed")
        platform = metadata["platform"]
        first = self._offsets[platform]
        # Reserve before sending: an ambiguous response must never reuse this offset.
        self._offsets[platform] += metadata["activity_count"]
        payload = dict(text=data, instant=created_at, metadata=dict(metadata, first=first))
        row = self.request("activity/submit", **self._scope, payload=payload)
        return SimpleNamespace(uuid_=row["item_id"])

    def verified_activities(self):
        rows = self.request("activity/list", **self._scope)
        if any(row["status"] == "review" for row in rows):
            raise RuntimeError("本地活动写回待核验，未自动重发")
        return {row["item_id"] for row in rows if row["status"] == "verified" and row["episode"]}

    def get_node(self, graph_id, uuid):
        node = self.request("read/node", graph_id=graph_id, uuid=uuid)
        return SimpleNamespace(**node) if node is not None else None

    def search(self, *, graph_id, scope, query, limit, reranker="rrf"):
        result = self.request("read/search", graph_id=graph_id, scope=scope, query=query,
                              limit=limit, reranker=reranker)
        return SimpleNamespace(**{scope: [SimpleNamespace(**row) for row in result[scope]]})

    def create(self, *, graph_id, name, description=None):
        return SimpleNamespace(**self.request("graph/create", graph_id=graph_id, name=name))

    def get(self, graph_id):
        return SimpleNamespace(**self.request("graph/get", graph_id=graph_id))

    def delete(self, *, graph_id):
        receipt = self.request("graph/delete", graph_id=graph_id)
        if receipt.get("graph_id") != graph_id or receipt.get("deleted") is not True:
            raise RuntimeError("Local graph deletion unconfirmed")

    def set_ontology(self, graph_id, ontology):
        return SimpleNamespace(**self.request("graph/ontology", graph_id=graph_id, ontology=ontology))


def _summary(row):
    return SimpleNamespace(**dict(row, progress=SimpleNamespace(**row["progress"])))


class LocalBatches:
    def __init__(self, request):
        self.request = request

    def create(self, *, metadata):
        return _summary(self.request("batch/create", metadata=metadata))

    def list(self, *, limit, cursor=None):
        page = self.request("batch/list", limit=limit, cursor=cursor)
        return SimpleNamespace(batches=[_summary(b) for b in page["batches"]],
                               next_cursor=page["next_cursor"])

    def add(self, *, batch_id, items):
        data = [dict(item.metadata, graph_id=item.graph_id, data=item.data) for item in items]
        return [SimpleNamespace(**row) for row in self.request("batch/add", batch_id=batch_id, items=data)]

    def get(self, *, batch_id):
        return _summary(self.request("batch/get", batch_id=batch_id))

    def process(self, *, batch_id):
        return _summary(self.request("batch/process", batch_id=batch_id))

    def list_items(self, *, batch_id, limit, cursor=None):
        page = self.request("batch/list_items", batch_id=batch_id, limit=limit, cursor=cursor)
        return SimpleNamespace(items=[SimpleNamespace(**row) for row in page["items"]],
                               next_cursor=page["next_cursor"])
