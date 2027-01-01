"""Regression: page reentry and stale start requests must not replace a run."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from flask import Flask

from app.api import simulation as api
from app.config import Config
from app.services import simulation_runner as runner
from app.services.simulation_manager import SimulationManager, SimulationStatus
from app.services.simulation_runner import RunnerStatus, SimulationRunner as R, SimulationRunState


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    for owner, key in ((Config, "OASIS_SIMULATION_DATA_DIR"), (R, "RUN_STATE_DIR"),
                       (SimulationManager, "SIMULATION_DATA_DIR")):
        monkeypatch.setattr(owner, key, str(tmp_path))
    for name in ("_run_states", "_processes", "_monitor_threads", "_stdout_files",
                 "_stderr_files", "_action_queues", "_graph_memory_enabled"):
        monkeypatch.setattr(R, name, {})
    manager = SimulationManager()
    sim = manager.create_simulation("project", "graph")
    sim.config_generated = True
    sim.status = SimulationStatus.READY
    manager._save_simulation_state(sim)
    path = tmp_path / sim.simulation_id
    for name, body in (("simulation_config.json", "{}"), ("reddit_profiles.json", "[]"),
                       ("twitter_profiles.csv", "name")):
        (path / name).write_text(body)
    monkeypatch.setattr(api.ProjectManager, "get_project", lambda _: SimpleNamespace(graph_id="graph"))
    popen = Mock(return_value=SimpleNamespace(pid=123, poll=lambda: None))
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(R, "_monitor_simulation", Mock())
    app = Flask(__name__)
    app.register_blueprint(api.simulation_bp)

    def start(**params):
        return app.test_client().post("/start", json={"simulation_id": sim.simulation_id, **params})

    yield path, start, popen
    for file in R._stdout_files.values():
        file.close()


def save_run(path, status):
    state = SimulationRunState(path.name, runner_status=status, started_at="first")
    R._save_run_state(state)
    R._sync_simulation_status(path.name, status)
    R._run_states.clear()
    for name in ("twitter_simulation.db", "reddit_simulation.db",
                 "twitter/actions.jsonl", "reddit/actions.jsonl"):
        file = path / name
        file.parent.mkdir(exist_ok=True)
        file.write_text("previous")


def snapshot(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("status", [RunnerStatus.RUNNING, RunnerStatus.COMPLETED,
                                    RunnerStatus.FAILED, RunnerStatus.STOPPED])
def test_reentry_preserves_previous_run(prepared, status):
    path, start, popen = prepared
    save_run(path, status)
    before = snapshot(path)
    for args in ({}, {"force": True}, {"force": True, "restart_started_at": "wrong"}):
        assert start(**args).status_code == 409
    assert snapshot(path) == before
    popen.assert_not_called()


@pytest.mark.parametrize("reason", ["graph_changed", "reader", "interview", "ipc", "script_missing"])
def test_confirmed_restart_rejected_before_cleanup(prepared, monkeypatch, reason):
    path, start, popen = prepared
    save_run(path, RunnerStatus.COMPLETED)
    if reason == "graph_changed":
        monkeypatch.setattr(api.ProjectManager, "get_project", lambda _: SimpleNamespace(graph_id="new"))
    elif reason == "reader":
        monkeypatch.setattr(api, "get_graph_readers", lambda _: ["report"])
    elif reason == "script_missing":
        monkeypatch.setattr(R, "SCRIPTS_DIR", str(path))
    elif reason == "ipc":
        monkeypatch.setattr(R, "check_env_alive", lambda _: True)
    else:
        R._processes[path.name] = object()
    before = snapshot(path)
    assert start(force=True, restart_started_at="first").status_code in (400, 409)
    assert snapshot(path) == before
    popen.assert_not_called()


@pytest.mark.parametrize("name", ["run_state.json", "twitter_simulation.db", "reddit/actions.jsonl"])
def test_orphan_files_block_even_single_platform_start(prepared, name):
    path, start, popen = prepared
    original = path / name
    original.parent.mkdir(exist_ok=True)
    original.write_text("incomplete")
    assert start(platform="twitter").status_code == 400
    assert original.read_text() == "incomplete"
    popen.assert_not_called()


@pytest.mark.parametrize("restart", [False, True])
def test_start_claims_once_and_only_archives_confirmed_run(prepared, restart):
    path, start, popen = prepared
    args = {}
    if restart:
        save_run(path, RunnerStatus.COMPLETED)
        args = {"force": True, "restart_started_at": "first"}
    response = start(**args)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["data"]["force_restarted"] is restart
    assert start(**args).status_code == 409
    assert popen.call_count == 1
    archives = list(path.glob("previous-*"))
    assert len(archives) == int(restart)
    if restart:
        assert (archives[0] / "twitter/actions.jsonl").read_text() == "previous"
        assert (archives[0] / "reddit_simulation.db").read_text() == "previous"


def test_concurrent_first_starts_have_one_owner(prepared, monkeypatch):
    _, start, popen = prepared
    gate = Barrier(2, timeout=5)
    launch = R.start_simulation

    def simultaneous(**params):
        gate.wait()
        return launch(**params)

    monkeypatch.setattr(R, "start_simulation", simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: start().status_code, range(2)))
    assert sorted(responses) == [200, 400]
    popen.assert_called_once()


@pytest.mark.parametrize("snapshot_exists", [False, True])
def test_slow_reader_cannot_replace_live_launch(prepared, monkeypatch, snapshot_exists):
    path, start, popen = prepared
    sid = path.name
    load = R._load_run_state
    missed, resume, initializing, release = Event(), Event(), Event(), Event()

    def slow_load(key):
        if missed.is_set():
            return load(key)
        missed.set()
        assert resume.wait(5)
        return load(key) if snapshot_exists else None

    def initialize(*args):
        initializing.set()
        assert release.wait(5)

    monkeypatch.setattr(R, "_load_run_state", slow_load)
    monkeypatch.setattr(runner.ZepGraphMemoryManager, "create_updater", initialize)
    app = Flask(__name__)
    app.register_blueprint(api.simulation_bp)
    with ThreadPoolExecutor(max_workers=2) as pool:
        reader = pool.submit(R.get_run_state, sid)
        try:
            assert missed.wait(3)
            launch = pool.submit(start, enable_graph_memory_update=True)
            assert initializing.wait(3)
            current = R.get_run_state(sid)
            assert current.launching
            resume.set()
            observed = reader.result(timeout=3)
            response = app.test_client().post("/stop", json={"simulation_id": sid})
            assert response.status_code == 409
            assert observed is current and R.get_run_state(sid) is current
            popen.assert_not_called()
        finally:
            resume.set()
            release.set()
        assert launch.result(timeout=5).status_code == 200
    popen.assert_called_once()


def test_stop_rejected_during_launch_then_accepted(prepared):
    path, start, popen = prepared
    entered, release = Event(), Event()
    process = SimpleNamespace(pid=123, poll=lambda: 0)

    def spawn(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return process

    popen.side_effect = spawn
    app = Flask(__name__)
    app.register_blueprint(api.simulation_bp)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(start)
        try:
            assert entered.wait(3)
            before = snapshot(path)
            response = app.test_client().post("/stop", json={"simulation_id": path.name})
            assert response.status_code == 409
            assert response.get_json()["success"] is False
            assert snapshot(path) == before and path.name not in R._manual_stop_requests
        finally:
            release.set()
        assert future.result().status_code == 200
    R._monitor_threads[path.name].join(timeout=2)
    assert R.stop_simulation(path.name).runner_status == RunnerStatus.STOPPED
    popen.assert_called_once()


def test_shutdown_waits_for_launch_and_terminates_registered_child(tmp_path, monkeypatch):
    for owner, attr in ((R, "RUN_STATE_DIR"), (SimulationManager, "SIMULATION_DATA_DIR"),
                        (Config, "OASIS_SIMULATION_DATA_DIR")):
        monkeypatch.setattr(owner, attr, str(tmp_path))
    for name in ("_run_states", "_processes", "_monitor_threads", "_action_queues",
                 "_graph_memory_enabled", "_stdout_files", "_stderr_files"):
        monkeypatch.setattr(R, name, {})
    monkeypatch.setattr(R, "_cleanup_done", False)
    monkeypatch.setattr(R, "_manual_stop_requests", set())
    monkeypatch.setattr(runner.ZepGraphMemoryManager, "_updaters", {})
    sid = SimulationManager().create_simulation("project", "graph").simulation_id
    (tmp_path / sid / "simulation_config.json").write_text("{}")
    spawning, release, closing, terminated = Event(), Event(), Event(), Event()
    child = SimpleNamespace(pid=123, poll=lambda: -15 if terminated.is_set() else None)
    stop = R.stop_simulation

    def spawn(*args, **kwargs):
        spawning.set()
        assert release.wait(5)
        return child

    def close(simulation_id, *, shutdown):
        assert shutdown and simulation_id == sid
        closing.set()
        return stop(simulation_id, shutdown=shutdown)

    monkeypatch.setattr(runner.subprocess, "Popen", spawn)
    monkeypatch.setattr(R, "stop_simulation", close)
    monkeypatch.setattr(R, "_terminate_process", lambda *_: terminated.set())
    with ThreadPoolExecutor(max_workers=2) as pool:
        started = pool.submit(R.start_simulation, sid)
        try:
            assert spawning.wait(3)
            cleanup = pool.submit(R.cleanup_all_simulations)
            assert closing.wait(3)
            assert not cleanup.done()
        finally:
            release.set()
        started.result(timeout=5)
        cleanup.result(timeout=8)
    assert terminated.is_set() and R._cleanup_done
    assert not R._processes and not R._monitor_threads and not R._manual_stop_requests
    assert R.get_run_state(sid).runner_status == RunnerStatus.STOPPED
    assert SimulationManager().get_simulation(sid).status == SimulationStatus.STOPPED


def test_orphan_starting_snapshot_is_not_a_live_launch(prepared):
    path, _, popen = prepared
    R._save_run_state(SimulationRunState(path.name, runner_status=RunnerStatus.STARTING,
                                        launching=True))
    R._run_states.clear()
    assert R.stop_simulation(path.name).runner_status == RunnerStatus.STOPPED
    popen.assert_not_called()


@pytest.mark.parametrize("when", ["before", "init_error", "after_init"])
def test_launch_interrupted_before_spawn(prepared, monkeypatch, when):
    path, _, popen = prepared
    monkeypatch.setattr(R, "_cleanup_done", when == "before")
    drained = Mock()

    def initialize(sid, graph):
        if when == "init_error":
            raise RuntimeError("initialization failed")
        R._cleanup_done = True

    monkeypatch.setattr(runner.ZepGraphMemoryManager, "create_updater", initialize)
    monkeypatch.setattr(runner.ZepGraphMemoryManager, "stop_updater", drained)
    with pytest.raises(RuntimeError, match="initialization failed" if when == "init_error" else "服务正在关闭"):
        R.start_simulation(path.name, graph_id="graph", enable_graph_memory_update=True)
    popen.assert_not_called()
    assert drained.call_count == int(when == "after_init")
    state = R.get_run_state(path.name)
    if when == "before":
        assert state is None
    else:
        assert state.runner_status == RunnerStatus.FAILED and not state.launching


def test_archive_failure_rolls_back_before_start(prepared, monkeypatch):
    path, start, popen = prepared
    save_run(path, RunnerStatus.COMPLETED)
    before = snapshot(path)
    rename = Path.rename

    def fail_one(file, target):
        if file == path / "reddit/actions.jsonl":
            raise OSError("archive error")
        return rename(file, target)

    monkeypatch.setattr(Path, "rename", fail_one)
    assert start(force=True, restart_started_at="first").status_code == 500
    assert snapshot(path) == before
    popen.assert_not_called()
