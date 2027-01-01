import httpx
import pytest

from app.config import Config
from app.models.project import Project, ProjectManager
from app.utils.memory_backend import local_for_graph


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(Config, "MEMORY_BACKEND", "local")
    monkeypatch.setattr(Config, "MEMORY_PORT", "7391")
    monkeypatch.setattr(Config, "MEMORY_TOKEN", "t" * 32)
    monkeypatch.setattr(Config, "LLM_API_KEY", "test")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.delenv("ZEP_API_URL", raising=False)
    p = ProjectManager.create_project()
    p.graph_id = "mirofish_local_123"
    ProjectManager.save_project(p)
    return p


@pytest.mark.parametrize("entry", ["constructor", "setter", "batch"])
@pytest.mark.parametrize("backend", ["local", "zep"])
def test_profile_graph_binding(local, monkeypatch, entry, backend):
    from types import SimpleNamespace
    from app.services import oasis_profile_generator as profiles
    from app.utils.local_memory import LocalMemoryClient

    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    monkeypatch.setattr(Config, "ZEP_API_KEY", "unused")
    cloud = ProjectManager.create_project()
    cloud.graph_id = "cloud"
    ProjectManager.save_project(cloud)
    target, other = (local, cloud) if backend == "local" else (cloud, local)
    calls, clients = [], []

    def search(**params):
        calls.append(("zep", params["graph_id"], params["scope"]))
        return SimpleNamespace(nodes=[], edges=[])

    def make_cloud(key):
        clients.append("zep")
        return SimpleNamespace(graph=SimpleNamespace(search=search))

    def request(self, route, **params):
        assert route == "read/search" and self.project_id == local.project_id
        calls.append(("local", params["graph_id"], params["scope"]))
        return {"edges": [], "nodes": []}

    monkeypatch.setattr(profiles, "get_zep_client", make_cloud)
    monkeypatch.setattr(LocalMemoryClient, "_request", request)
    generator = profiles.OasisProfileGenerator(graph_id=target.graph_id if entry == "constructor" else None)
    if entry == "batch":
        generator.generate_profiles_from_entities([], graph_id=target.graph_id)
    elif entry == "setter":
        generator.set_graph_id(target.graph_id)
    assert generator.graph_id == target.graph_id
    generator.set_graph_id(target.graph_id)
    with pytest.raises(ValueError, match="更换图谱"):
        generator.generate_profiles_from_entities([], graph_id=other.graph_id)
    generator._search_zep_for_entity(SimpleNamespace(name="甲", uuid="n"))
    assert sorted(calls) == [(backend, target.graph_id, s) for s in ("edges", "nodes")]
    assert clients == (["zep"] if backend == "zep" else [])


def test_old_project_and_switch(local, monkeypatch):
    assert not Config.validate()
    old = local.to_dict()
    del old["memory_backend"]
    assert Project.from_dict(old).memory_backend == "zep"
    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    assert local_for_graph(local.graph_id).project_id == local.project_id
    with pytest.raises(ValueError):
        local_for_graph("mirofish_local_orphan")
    local.memory_backend = "zep"
    with pytest.raises(ValueError):
        ProjectManager.save_project(local)


def test_conflicting_owners(local):
    another = ProjectManager.create_project()
    another.graph_id = local.graph_id
    ProjectManager.save_project(another)
    with pytest.raises(ValueError):
        local_for_graph(local.graph_id)


@pytest.mark.parametrize("broken", ['{"name":"private', '[]', '{"created_at":null}'])
def test_damaged_neighbor_isolated_for_reads_only(local, tmp_path, monkeypatch, caplog, broken):
    from types import SimpleNamespace
    from flask import Flask
    from app.api import graph

    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    monkeypatch.setattr(Config, "ZEP_API_KEY", "unused")
    cloud = ProjectManager.create_project()
    cloud.graph_id = "cloud"
    ProjectManager.save_project(cloud)
    damaged = ProjectManager.create_project()
    (tmp_path / damaged.project_id / "project.json").write_text(broken)
    calls = []

    def builder(client):
        return SimpleNamespace(
            get_graph_data=lambda gid: calls.append((gid, client and client.project_id)),
            delete_graph=lambda gid: pytest.fail("unsafe delete"),
        )

    monkeypatch.setattr(graph, "_builder", builder)
    monkeypatch.setattr(graph, "_active_graph_consumers", lambda gid: [])
    with Flask(__name__).app_context():
        for gid in (cloud.graph_id, local.graph_id):
            assert graph.get_graph_data(gid).get_json()["success"]
            with pytest.raises(ValueError, match="归属"):
                graph._delete_cloud_graph_if_present(gid)
        assert graph.get_graph_data("unresolved")[1] == 500
    assert calls == [("cloud", None), (local.graph_id, local.project_id)]
    assert {p.project_id for p in ProjectManager.list_projects()} == {cloud.project_id, local.project_id}
    assert damaged.project_id in caplog.text and "private" not in caplog.text


def test_local_id_without_backend_never_routes_to_cloud(local, tmp_path, monkeypatch):
    import json

    data = local.to_dict()
    del data["memory_backend"]
    (tmp_path / local.project_id / "project.json").write_text(json.dumps(data))
    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    with pytest.raises(ValueError, match="不匹配"):
        local_for_graph(local.graph_id)


def test_no_cloud_fallback(local, monkeypatch):
    monkeypatch.setattr(Config, "ZEP_API_KEY", "unused")
    calls = []

    def offline(url, **kwargs):
        calls.append(url)
        assert kwargs["json"]["project_id"] == local.project_id
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "post", offline)
    with pytest.raises(httpx.ConnectError):
        local_for_graph(local.graph_id).graph.get(local.graph_id)
    assert calls == ["http://127.0.0.1:7391/v1/graph/get"]


@pytest.mark.parametrize("field,bad", [("MEMORY_PORT", "0"), ("MEMORY_TOKEN", "short"),
                                       ("MEMORY_BACKEND", "other")])
def test_local_config(local, monkeypatch, field, bad):
    monkeypatch.setattr(Config, field, bad)
    assert Config.validate()


def test_official_builder_uses_local_batch_and_checks_items(local, monkeypatch):
    from app.api.graph import _builder
    from app.utils.local_memory import LocalMemoryClient
    from memory_local.batches import items_for

    sent = []
    graph = local.graph_id
    batch = {"batch_id": "batch", "progress": {}, "registered": "2026-01-01T00:00:00Z"}

    def request(self, route, **kw):
        assert self.project_id == local.project_id
        sent.append(route)
        if route == "graph/ontology":
            assert kw == dict(graph_id=graph, ontology={"entity_types": []})
            return {}
        if route == "batch/create":
            meta = kw["metadata"]
            batch.update(meta, operation_id=meta["mirofish_operation_id"])
            return batch
        assert kw["batch_id"] == "batch"
        if route == "batch/add":
            return items_for(batch, kw["items"])
        if route == "batch/process":
            return dict(batch, status="queued")
        if route == "batch/get":
            return dict(batch, status="succeeded")
        if route == "batch/list_items":
            return dict(items=[dict(status="succeeded", episode_uuid="episode", sequence_index=0)],
                        next_cursor=None)
        pytest.fail(route)

    monkeypatch.setattr(LocalMemoryClient, "_request", request)
    builder = _builder(local_for_graph(graph))
    builder.set_ontology(graph, {"entity_types": []})
    submission = builder.add_text_batches(graph, ["交接"])
    assert builder._wait_for_batch(submission) == ["episode"]
    assert sent == ["graph/ontology", "batch/create", "batch/add", "batch/process",
                    "batch/get", "batch/list_items"]


def test_official_readers_share_local_graph(local, monkeypatch):
    from app.services.zep_entity_reader import ZepEntityReader
    from app.services.zep_tools import ZepToolsService
    from app.utils.local_memory import LocalMemoryClient

    node = dict(uuid="n", name="甲", summary="交班", attributes={}, labels=["Entity", "Person"])

    def request(self, route, **kw):
        assert self.project_id == local.project_id and kw["graph_id"] == local.graph_id
        if route == "read/search":
            assert kw["reranker"] == "cross_encoder"
            return {"edges": [{"uuid": "e", "fact": "已交班"}]}
        if route == "read/node":
            assert kw["uuid"] == "n"
            return node
        assert route in ("read/nodes", "read/edges")
        return dict(data=[node] if route == "read/nodes" else [], next_cursor=None)

    monkeypatch.setattr(LocalMemoryClient, "_request", request)
    reader = ZepEntityReader(graph_id=local.graph_id)
    assert reader.get_entity_with_context(local.graph_id, "n").name == "甲"
    tools = ZepToolsService(graph_id=local.graph_id)
    assert tools.search_graph(local.graph_id, "交班").facts == ["已交班"]
    assert tools.get_node_detail("n").name == "甲"


@pytest.mark.parametrize("failure", ["none", "review", "lost"])
def test_official_writeback_checks_receipts(local, monkeypatch, failure):
    from app.services.zep_graph_memory_updater import AgentActivity, ZepGraphMemoryUpdater
    from app.utils.local_memory import LocalMemoryClient
    from memory_local.activities import activity_item

    writes, polls = [], []

    def request(self, route, **kw):
        assert kw["graph_id"] == local.graph_id and kw["simulation_id"] == "sim"
        if route == "activity/submit":
            row = activity_item(self.project_id, kw, kw.pop("payload"))
            writes.append(row)
            if failure == "lost":
                raise httpx.ReadTimeout("response missing")
            return {"item_id": row["item_id"]}
        assert route == "activity/list"
        polls.append(kw)
        state = "review" if failure == "review" else "verified" if len(polls) > 1 else "queued"
        return [dict(item_id=w["item_id"], status=state, episode="episode") for w in writes]

    monkeypatch.setattr(LocalMemoryClient, "_request", request)
    updater = ZepGraphMemoryUpdater(local.graph_id, simulation_id="sim")
    updater.SEND_INTERVAL = 0
    for platform in ("twitter", "reddit", "twitter"):
        action = AgentActivity(platform=platform, agent_id=1, agent_name="甲",
                               action_type="CREATE_POST", action_args={"content": "交班"},
                               round_num=1, timestamp="2026-07-22T12:00:00+08:00")
        updater._send_batch_activities([action], platform)
    assert [w["first"] for w in writes] == [0, 0, 1]
    assert len({w["run_id"] for w in writes}) == 1
    if failure == "lost":
        assert updater.get_stats()["failed_count"] == 3
    elif failure == "review":
        with pytest.raises(RuntimeError, match="待核验"):
            updater._wait_for_pending_episodes()
    else:
        updater._wait_for_pending_episodes()
        assert len(polls) == 2 and updater.get_stats()["pending_episode_count"] == 0
    assert len(writes) == 3


@pytest.mark.parametrize("case, status", [
    ("lost_tail", 409), ("missing", 409), ("different_run", 409), ("bad_flag", 409),
    ("queued", 409), ("review", 409), ("empty", 409), ("missing_source", 409),
    ("offline", 503), ("disabled", 200), ("verified", 200), ("busy_graph", 409),
    ("disabled_offline", 503), ("disabled_missing_source", 409),
    ("disabled_queued", 409), ("disabled_review", 409),
])
def test_restart_report_barrier(local, tmp_path, monkeypatch, case, status):
    from types import SimpleNamespace
    from flask import Flask
    from app.api import report
    from app.models.project import ProjectStatus
    from app.services.simulation_manager import SimulationManager
    from app.services.simulation_runner import RunnerStatus, SimulationRunState, SimulationRunner as Runner
    from app.utils.local_memory import LocalMemoryClient

    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path / "sims"))
    monkeypatch.setattr(Runner, "RUN_STATE_DIR", SimulationManager.SIMULATION_DATA_DIR)
    monkeypatch.setattr(Runner, "_run_states", {})
    local.status = ProjectStatus.GRAPH_COMPLETED
    local.simulation_requirement = "交班"
    ProjectManager.save_project(local)
    sid = SimulationManager().create_simulation(local.project_id, local.graph_id).simulation_id
    scope = dict(graph_id=local.graph_id, simulation_id=sid, run_id="r")
    receipt = dict(scope, enabled=True, count=1)
    if case == "different_run":
        receipt["simulation_id"] = "different"
    elif case in ("missing", "lost_tail"):
        receipt = None
    elif case == "bad_flag":
        receipt = {"enabled": 0}
    elif case.startswith("disabled"):
        receipt = {"enabled": False}
    initial = RunnerStatus.STOPPING if case == "lost_tail" else RunnerStatus.COMPLETED
    Runner._save_run_state(SimulationRunState(sid, runner_status=initial, memory_run=receipt))
    Runner._run_states.clear()
    if case == "lost_tail":
        Runner.stop_simulation(sid)
        Runner._run_states.clear()
    calls, cached = [], []

    def read(self, route, **params):
        calls.append(route)
        assert params == ({"graph_id": local.graph_id} if route == "activity/integrity" else scope)
        if case in ("offline", "disabled_offline"):
            raise httpx.ConnectError("offline")
        if route == "activity/integrity":
            return dict(complete=case not in (
                "missing_source", "disabled_missing_source", "disabled_queued", "disabled_review",
            ))
        assert route == "activity/list"
        if case == "empty":
            return []
        return [dict(status=case if case in ("queued", "review") else "verified", count=1, episode="e")]

    def cache(key):
        cached.append(key)
        return SimpleNamespace(report_id="saved", status=report.ReportStatus.COMPLETED)

    monkeypatch.setattr(LocalMemoryClient, "_request", read)
    if case == "busy_graph":
        monkeypatch.setattr(report.ZepGraphMemoryManager, "get_simulation_ids_for_graph", lambda _: ["other"])
    monkeypatch.setattr(report.ReportManager, "get_report_by_simulation", cache)
    monkeypatch.setattr(report, "TaskManager", lambda: pytest.fail("unexpected report task"))
    app = Flask(__name__)
    app.add_url_rule("/generate", view_func=report.generate_report, methods=["POST"])
    for force in ([False] if status == 200 else [False, True]):
        response = app.test_client().post("/generate", json={"simulation_id": sid, "force_regenerate": force})
        assert response.status_code == status
        if status == 200:
            assert response.get_json()["data"]["already_generated"]
    assert cached == ([sid] if status == 200 else [])
    if case.startswith("disabled"):
        assert calls == ["activity/integrity"] * (1 if status == 200 else 2)
    if case in ("lost_tail", "missing", "different_run", "bad_flag", "busy_graph"):
        assert calls == []


def test_local_drain_returns_receipt_only_after_final_log(local, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.services.simulation_runner import (
        RunnerStatus, SimulationRunState, SimulationRunner as Runner, ZepGraphMemoryManager as Updates,
    )
    from app.utils.local_memory import LocalMemoryClient

    sid = "sim_tail"
    calls = []

    def request(self, route, **params):
        calls.append((route, params["run_id"]))
        if route == "activity/submit":
            return {"item_id": "item"}
        assert route == "activity/list"
        return [dict(item_id="item", episode="episode", status="verified")]

    monkeypatch.setattr(LocalMemoryClient, "_request", request)
    monkeypatch.setattr(Updates, "_updaters", {})
    monkeypatch.setattr(Runner, "_processes", {sid: SimpleNamespace(poll=lambda: 0, wait=lambda: 0)})
    monkeypatch.setattr(Runner, "_graph_memory_enabled", {sid: True})
    monkeypatch.setattr(Runner, "_run_states", {sid: SimulationRunState(sid)})
    monkeypatch.setattr(Runner, "_sync_simulation_status", lambda *_: None)
    monkeypatch.setattr(Runner, "RUN_STATE_DIR", str(tmp_path))
    log = tmp_path / sid / "twitter" / "actions.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"agent_id":1,"agent_name":"甲","action_type":"CREATE_POST","action_args":{"content":"交班"}}')
    updater = Updates.create_updater(sid, local.graph_id)
    updater.SEND_INTERVAL = 0
    Runner._monitor_simulation(sid)
    Runner._run_states.clear()
    state = Runner.get_run_state(sid)
    assert state.runner_status == RunnerStatus.COMPLETED
    run_id = updater.client.graph.run_id
    assert state.memory_run == dict(enabled=True, graph_id=local.graph_id, simulation_id=sid, run_id=run_id, count=1)
    assert calls == [("activity/submit", run_id), ("activity/list", run_id)]


def test_missing_updater_cannot_consume_tail(tmp_path, monkeypatch):
    from app.services.simulation_runner import SimulationRunner as Runner, SimulationRunState

    state = SimulationRunState("sim_lost")
    monkeypatch.setattr(Runner, "_graph_memory_enabled", {state.simulation_id: True})
    log = tmp_path / "actions.jsonl"
    log.write_text('{"agent_id":1}\n')
    with pytest.raises(RuntimeError, match="写回器已丢失"):
        Runner._read_action_log(log, 0, state, "twitter", final=True)
    assert not state.recent_actions


def test_dropped_queue_item_has_no_receipt(local):
    from app.services.zep_graph_memory_updater import ZepGraphMemoryUpdater

    updater = ZepGraphMemoryUpdater(local.graph_id, simulation_id="sim_lost")
    updater._total_activities = 1
    with pytest.raises(RuntimeError, match="数量不一致"):
        updater.stop()


@pytest.mark.parametrize("case, end, reason", [
    ("steady", 705, None),
    ("unchanged", 600, "未取得新进展"),
    ("duplicates", 690, "未取得新进展"),
    ("ceiling", 1200, "达到总时限"),
    ("late", 601, "未取得新进展"),
])
def test_local_wait_renews_only_for_new_receipts(local, monkeypatch, case, end, reason):
    from types import SimpleNamespace
    from app.services import zep_graph_memory_updater as module

    now = 0
    polls = []
    updater = module.ZepGraphMemoryUpdater(local.graph_id, simulation_id="sim")
    updater._pending_episode_uuids = ["a", "b", "c"]

    def advance(seconds):
        nonlocal now
        now += seconds

    def verified():
        polls.append(now)
        if case == "late":
            advance(601)
            return {"a", "b", "c"}
        if case == "steady":
            return {k for k, t in zip("abc", (90, 507, 705)) if now >= t}
        if case == "ceiling":
            return {k for k, t in zip("abc", (495, 996, 1200)) if now >= t}
        if case == "duplicates" and now >= 90:
            return {"a", "unrelated"}
        return {"unrelated"}

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(updater.client.graph, "verified_activities", verified)
    if reason:
        with pytest.raises(TimeoutError, match=reason):
            updater.stop()
        count = len(polls)
        with pytest.raises(TimeoutError, match=reason):
            updater.stop()
        assert len(polls) == count
    else:
        updater.stop()
        assert updater.get_stats()["pending_episode_count"] == 0
    assert now == end


def test_cloud_profile_client_failure_keeps_official_fallback(local, monkeypatch):
    from app.services import oasis_profile_generator as profiles

    def unavailable(key):
        raise RuntimeError("offline")

    monkeypatch.setattr(Config, "MEMORY_BACKEND", "zep")
    monkeypatch.setattr(profiles, "get_zep_client", unavailable)
    generator = profiles.OasisProfileGenerator(zep_api_key="unused", graph_id="cloud")
    assert generator._search_zep_for_entity(None)["facts"] == []
    with pytest.raises(ValueError, match="更换图谱"):
        generator.set_graph_id(local.graph_id)
