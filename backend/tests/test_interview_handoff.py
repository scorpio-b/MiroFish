"""A live interview process is not a simulation still producing actions."""
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from flask import Flask

from app.api import simulation as simulation_api
from app.api import report_bp
from app.services.simulation_manager import SimulationManager
from app.services.simulation_runner import (
    RunnerStatus, SimulationRunner as Runner, SimulationRunState, ZepGraphMemoryManager,
)


@pytest.mark.parametrize(
    "fault, expected",
    [(None, RunnerStatus.COMPLETED), ("missing_end", RunnerStatus.FAILED),
     ("bad_tail", RunnerStatus.FAILED), ("drain", RunnerStatus.FAILED),
     ("bad_tail_and_drain", RunnerStatus.FAILED),
     ("exit", RunnerStatus.FAILED), ("manual", RunnerStatus.STOPPED),
     ("manual_exit", RunnerStatus.FAILED), ("manual_signal", RunnerStatus.STOPPED),
     ("manual_bad_tail", RunnerStatus.FAILED)],
)
def test_parallel_interview_handoff(tmp_path, monkeypatch, fault, expected):
    sid = "sim_handoff"
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING,
                               twitter_running=True, reddit_running=True)
    process = SimpleNamespace(returncode=None)
    process.poll = lambda: process.returncode
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: process}, "_graph_memory_enabled": {sid: True},
        "_manual_stop_requests": {sid} if (fault or "").startswith("manual") else set(),
        "_sync_simulation_status": lambda *_: None,
        "_terminate_process": lambda *_: setattr(process, "returncode", -15),
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    received, drained, waited = [], [], []
    updater = SimpleNamespace(add_activity_from_dict=lambda d, p: received.append((p, d["agent_id"])))
    monkeypatch.setattr(ZepGraphMemoryManager, "get_updater", lambda _: updater)
    end = '{"event_type":"simulation_end"}\n'
    for platform in ("twitter", "reddit"):
        log = tmp_path / sid / platform / "actions.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text('{"agent_id":1}\n' + (end if platform == "twitter" else '{"agent_'))

    def enter_interview(_):
        with log.open("a") as stream:
            stream.write('id":2}\n')
            if fault != "missing_end":
                stream.write(end)
            if fault in ("bad_tail", "bad_tail_and_drain", "manual_bad_tail"):
                stream.write('{"agent_')
        return True

    def drain(_):
        drained.append(state.runner_status)
        if fault in ("drain", "bad_tail_and_drain"):
            raise RuntimeError("receipt missing")
        if fault in ("exit", "manual_exit"):
            process.returncode = 1
        if fault == "manual_signal":
            process.returncode = -15

    def wait():
        waited.append(state.runner_status)
        assert Runner._finalization_lock(sid).acquire(blocking=False)
        Runner._finalization_lock(sid).release()
        assert Runner.cleanup_simulation_logs(sid)["pending"]
        assert log.exists()
        if fault is None:
            assert Runner.stop_simulation(sid).runner_status == RunnerStatus.COMPLETED
            assert process.returncode == -15
        process.returncode = 0

    process.wait = wait
    monkeypatch.setattr(Runner, "check_env_alive", enter_interview)
    monkeypatch.setattr(ZepGraphMemoryManager, "stop_updater", drain)
    Runner._monitor_simulation(sid)
    assert drained == [RunnerStatus.STOPPING]
    assert received == [("twitter", 1), ("reddit", 1), ("reddit", 2)]
    assert waited == [expected]
    assert Runner.get_run_state(sid).runner_status == expected
    if fault == "manual_exit":
        assert "访谈进程异常退出: 1" in state.error
    if fault in ("bad_tail_and_drain", "manual_bad_tail"):
        assert "活动日志损坏" in state.error
        assert "receipt missing" not in state.error
    assert sid not in Runner._processes


@pytest.mark.parametrize("local", [True, False])
def test_failed_drain_while_monitor_only_waits_for_interview(tmp_path, monkeypatch, local):
    sid = "sim_waiting"
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING,
                               twitter_running=True, reddit_running=True)
    for platform in ("twitter", "reddit"):
        path = tmp_path / sid / platform / "actions.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text('{"event_type":"simulation_end"}\n')

    attempts = []

    def drain():
        attempts.append(state.runner_status)
        if len(attempts) == 1:
            raise TimeoutError("missing receipt")
        return {"enabled": True, "count": 0} if local else None

    def wait():
        # The monitor published FAILED before entering process.wait().
        assert state.runner_status == RunnerStatus.FAILED
        if local:
            with pytest.raises(RuntimeError, match="missing receipt"):
                Runner.stop_simulation(sid)
            assert state.runner_status == RunnerStatus.FAILED and not state.memory_run
        else:
            assert Runner.stop_simulation(sid).runner_status == RunnerStatus.STOPPED
        assert sid not in Runner._manual_stop_requests
        assert ZepGraphMemoryManager.get_updater(sid) is None

    process = SimpleNamespace(poll=lambda: None, wait=wait)
    monitor = SimpleNamespace(is_alive=lambda: True, join=lambda **kw: pytest.fail("no drain owner"))
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: process}, "_monitor_threads": {sid: monitor},
        "_manual_stop_requests": set(), "_graph_memory_enabled": {sid: True},
        "_sync_simulation_status": lambda *_: None, "_terminate_process": lambda *_: None,
        "check_env_alive": lambda _: True,
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    monkeypatch.setattr(ZepGraphMemoryManager, "_updaters", {sid: SimpleNamespace(stop=drain)})
    Runner._monitor_simulation(sid)
    assert attempts == [RunnerStatus.STOPPING, RunnerStatus.STOPPING]


@pytest.mark.parametrize("code, primary", [(7, "进程退出码: 7"), (0, "缺少结束标记")])
def test_cloud_recovery_cannot_erase_producer_failure(tmp_path, monkeypatch, code, primary):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sid = SimulationManager().create_simulation("p", "graph").simulation_id
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING,
                               twitter_running=True, reddit_running=True)
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: SimpleNamespace(poll=lambda: code)},
        "_monitor_threads": {}, "_manual_stop_requests": set(), "_graph_memory_enabled": {sid: True},
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    attempts = []

    def drain():
        attempts.append(1)
        if len(attempts) == 1:
            raise TimeoutError("secondary error")

    monkeypatch.setattr(ZepGraphMemoryManager, "_updaters", {sid: SimpleNamespace(stop=drain)})
    Runner._monitor_simulation(sid)
    first = state.error
    assert primary in first
    with pytest.raises(RuntimeError, match=primary):
        Runner.stop_simulation(sid)
    assert len(attempts) == 2 and ZepGraphMemoryManager.get_updater(sid) is None
    Runner._run_states.clear()
    run = Runner.get_run_state(sid)
    meta = SimulationManager().get_simulation(sid)
    assert run.runner_status == RunnerStatus.FAILED and meta.status.value == "failed"
    assert run.error == meta.error == first


@pytest.mark.parametrize("early_exit", [7, -15, None])
def test_stop_must_not_claim_an_already_exited_child(tmp_path, monkeypatch, early_exit):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sid = SimulationManager().create_simulation("p", "graph").simulation_id
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING,
                               twitter_running=True, reddit_running=True)
    child = SimpleNamespace(returncode=early_exit)
    entered, resume = Event(), Event()

    def poll():
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
        return child.returncode

    child.poll = poll

    def terminate(process, _):
        assert process.returncode is None
        process.returncode = -15

    monitor = Thread(target=Runner._monitor_simulation, args=(sid,))
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: child}, "_monitor_threads": {sid: monitor},
        "_manual_stop_requests": set(), "_graph_memory_enabled": {sid: False},
        "_terminate_process": terminate,
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    monkeypatch.setattr(ZepGraphMemoryManager, "_updaters", {})
    app = Flask(__name__)
    app.register_blueprint(simulation_api.simulation_bp)
    app.register_blueprint(report_bp, url_prefix="/report")
    client = app.test_client()
    monitor.start()
    try:
        assert entered.wait(3)
        result = client.post("/stop", json={"simulation_id": sid})
        assert result.status_code == 202
    finally:
        resume.set()
        monitor.join(5)
    assert not monitor.is_alive() and sid not in Runner._manual_stop_requests
    Runner._run_states.clear()
    final = Runner.get_run_state(sid)
    if early_exit is None:
        assert final.runner_status == RunnerStatus.STOPPED and not final.error
    else:
        assert final.runner_status == RunnerStatus.FAILED
        assert f"进程退出码: {early_exit}" in final.error
        assert client.post("/report/generate", json={"simulation_id": sid}).status_code == 409


@pytest.mark.parametrize("code, expected", [
    (1, RunnerStatus.FAILED), (7, RunnerStatus.FAILED),
    (0, RunnerStatus.STOPPED), (-15, RunnerStatus.STOPPED), (-9, RunnerStatus.STOPPED),
])
@pytest.mark.parametrize("monitored", [True, False])
def test_exit_during_manual_stop(tmp_path, monkeypatch, code, expected, monitored):
    sid = "sim-signal"
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING)
    process = SimpleNamespace(returncode=None)
    process.poll = lambda: process.returncode
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: process}, "_monitor_threads": {},
        "_manual_stop_requests": set(), "_graph_memory_enabled": {sid: False},
        "_terminate_process": lambda *_: setattr(process, "returncode", code),
        "_sync_simulation_status": lambda *_: None,
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    if monitored:
        monitor = SimpleNamespace(is_alive=lambda: sid in Runner._monitor_threads,
                                  join=lambda timeout: Runner._monitor_simulation(sid))
        Runner._monitor_threads[sid] = monitor
    if expected == RunnerStatus.FAILED:
        with pytest.raises(RuntimeError, match=f"进程退出码: {code}"):
            Runner.stop_simulation(sid)
    else:
        assert Runner.stop_simulation(sid).runner_status == expected
    Runner._run_states.clear()
    assert Runner.get_run_state(sid).runner_status == expected


def test_stop_racing_natural_completion_returns_completed(tmp_path, monkeypatch):
    sid = "sim-finished"
    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING)
    monitor = SimpleNamespace(is_alive=lambda: sid in Runner._monitor_threads,
                              join=lambda timeout: Runner._monitor_simulation(sid))
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: SimpleNamespace(poll=lambda: 0)}, "_monitor_threads": {sid: monitor},
        "_manual_stop_requests": set(), "_graph_memory_enabled": {sid: False},
        "_sync_simulation_status": lambda *_: None,
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    app = Flask(__name__)
    app.register_blueprint(simulation_api.simulation_bp)
    response = app.test_client().post("/stop", json={"simulation_id": sid})
    assert response.status_code == 200
    assert response.get_json()["data"]["runner_status"] == "completed"
    assert state.runner_status == RunnerStatus.COMPLETED and not state.error


@pytest.mark.parametrize("exit_before_poll", [False, True])
def test_unmonitored_stop_preserves_failed_exit(tmp_path, monkeypatch, exit_before_poll):
    sid = "sim-exited"
    child = SimpleNamespace(returncode=7 if exit_before_poll else None)
    child.poll = lambda: child.returncode

    def lost(process, _):
        assert not exit_before_poll
        process.returncode = 7
        raise ProcessLookupError

    state = SimulationRunState(sid, runner_status=RunnerStatus.RUNNING)
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {sid: state},
        "_processes": {sid: child}, "_monitor_threads": {},
        "_graph_memory_enabled": {}, "_manual_stop_requests": set(),
        "_terminate_process": lost, "_sync_simulation_status": lambda *_: None,
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    with pytest.raises(RuntimeError, match="进程退出码: 7"):
        Runner.stop_simulation(sid)
    Runner._run_states.clear()
    assert Runner.get_run_state(sid).runner_status == RunnerStatus.FAILED
    assert sid not in Runner._manual_stop_requests


@pytest.mark.parametrize("shutdown", [False, True])
def test_failed_interview_can_exit_without_writer(monkeypatch, shutdown):
    sid = "sim-failed-live"
    state = SimulationRunState(sid, runner_status=RunnerStatus.FAILED, error="first")
    process = SimpleNamespace(poll=lambda: None)
    released = []
    monkeypatch.setattr(Runner, "_processes", {sid: process})
    monkeypatch.setattr(Runner, "_run_states", {sid: state})
    monkeypatch.setattr(Runner, "_terminate_process", lambda child, _: released.append(child))
    monkeypatch.setattr(ZepGraphMemoryManager, "_updaters", {})
    with pytest.raises(RuntimeError, match="first"):
        Runner.stop_simulation(sid, shutdown=shutdown)
    assert released == [process]
    assert state.runner_status == RunnerStatus.FAILED and state.error == "first"


def test_cleanup_keeps_first_local_failure_on_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sid = SimulationManager().create_simulation("p", "graph").simulation_id
    for attr, value in {
        "RUN_STATE_DIR": str(tmp_path), "_run_states": {}, "_processes": {},
        "_monitor_threads": {}, "_graph_memory_enabled": {sid: True},
        "_manual_stop_requests": set(),
    }.items():
        monkeypatch.setattr(Runner, attr, value)
    primary = "本地活动写回超时（未取得新进展），仍有 1 批待核验"
    Runner._save_run_state(SimulationRunState(sid, runner_status=RunnerStatus.FAILED, error=primary))
    Runner._sync_simulation_status(sid, RunnerStatus.FAILED, primary)
    monkeypatch.setattr(ZepGraphMemoryManager, "get_updater", lambda _: object())

    def drain(_):
        assert SimulationManager().get_simulation(sid).error == primary
        if disconnected:
            raise ConnectionRefusedError("Connection refused")
        return {"enabled": True, "count": 3}

    monkeypatch.setattr(ZepGraphMemoryManager, "stop_updater", drain)
    for disconnected in (True, False):
        with pytest.raises(RuntimeError) as exc:
            Runner.stop_simulation(sid)
        assert str(exc.value) == primary
        if disconnected:
            assert isinstance(exc.value.__cause__, ConnectionRefusedError)
        Runner._run_states.clear()
        run = Runner.get_run_state(sid)
        meta = SimulationManager().get_simulation(sid)
        assert run.error == meta.error == primary
        assert run.runner_status == RunnerStatus.FAILED
        assert meta.status.value == "failed"
        assert not run.memory_run
        assert sid not in Runner._manual_stop_requests


def test_stop_after_process_loss_keeps_persisted_monitor_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    sid = SimulationManager().create_simulation("p", "graph").simulation_id
    monkeypatch.setattr(Runner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(Runner, "_run_states", {})
    primary = "双平台推演缺少结束标记，无法确认活动完整"
    Runner._save_run_state(SimulationRunState(sid, runner_status=RunnerStatus.STOPPING, error=primary))
    Runner._sync_simulation_status(sid, RunnerStatus.STOPPING, primary)
    monkeypatch.setattr(ZepGraphMemoryManager, "stop_updater", lambda _: pytest.fail("no updater"))
    for error in (RuntimeError, ValueError):
        Runner._run_states.clear()
        with pytest.raises(error):
            Runner.stop_simulation(sid)
        Runner._run_states.clear()
        run = Runner.get_run_state(sid)
        meta = SimulationManager().get_simulation(sid)
        assert run.error == meta.error == primary
        assert run.runner_status == RunnerStatus.FAILED and meta.status.value == "failed"
        assert not run.memory_run and sid not in Runner._manual_stop_requests


@pytest.mark.parametrize("platform", ["twitter", "reddit"])
@pytest.mark.parametrize("split", [1, 2])
def test_split_utf8_keeps_first_unread_byte(tmp_path, monkeypatch, platform, split):
    state = SimulationRunState("sim_split")
    received = []
    updater = SimpleNamespace(add_activity_from_dict=lambda row, p: received.append((p, row["agent_name"])))
    monkeypatch.setattr(Runner, "_graph_memory_enabled", {state.simulation_id: True})
    monkeypatch.setattr(ZepGraphMemoryManager, "get_updater", lambda _: updater)
    path = tmp_path / "actions.jsonl"
    first = '{"agent_name":"顾宁"}\n'.encode()
    last = '{"agent_name":"陈舟"}'.encode()
    cut = last.index("陈".encode()) + split
    path.write_bytes(first + last[:cut])
    offset = Runner._read_action_log(path, 0, state, platform)
    assert offset == len(first)
    with path.open("ab") as stream:
        stream.write(last[cut:])
    assert Runner._read_action_log(path, offset, state, platform) == offset
    end = Runner._read_action_log(path, offset, state, platform, final=True)
    assert end == len(first + last)
    assert received == [(platform, "顾宁"), (platform, "陈舟")]
    path.write_bytes(first)
    with pytest.raises(RuntimeError, match="被截短"):
        Runner._read_action_log(path, end, state, platform)


def test_invalid_utf8_rejected_at_end(tmp_path):
    path = tmp_path / "actions.jsonl"
    path.write_bytes(b'{"agent_name":"\xe9')
    with pytest.raises(ValueError, match="活动日志损坏"):
        Runner._read_action_log(path, 0, SimulationRunState("sim_bad"), "twitter", final=True)


@pytest.mark.parametrize("initial, expected, close_error", [
    (RunnerStatus.RUNNING, RunnerStatus.STOPPED, False),
    (RunnerStatus.COMPLETED, RunnerStatus.COMPLETED, False),
    (RunnerStatus.COMPLETED, RunnerStatus.COMPLETED, True),
])
def test_stop_endpoint_preserves_runner_result(tmp_path, monkeypatch, initial, expected, close_error):
    monkeypatch.setattr(SimulationManager, "SIMULATION_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(Runner, "RUN_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(Runner, "_run_states", {})
    sid = SimulationManager().create_simulation("p", "graph").simulation_id
    Runner._save_run_state(SimulationRunState(sid, runner_status=initial))
    Runner._sync_simulation_status(sid, initial)
    monkeypatch.setattr(Runner, "_processes", {sid: SimpleNamespace(poll=lambda: None)})
    calls = []

    def close(process, simulation_id):
        calls.append(simulation_id)
        if close_error:
            raise RuntimeError("interview did not exit")

    monkeypatch.setattr(Runner, "_terminate_process", close)
    with Flask(__name__).test_request_context("/stop", method="POST", json={"simulation_id": sid}):
        response = simulation_api.stop_simulation()
        if close_error:
            assert response[1] == 500
        else:
            assert response.get_json()["data"]["runner_status"] == expected.value
    assert calls == [sid]
    Runner._run_states.clear()
    assert Runner.get_run_state(sid).runner_status == expected
    assert SimulationManager().get_simulation(sid).status.value == expected.value
