"""A live interview process is not a simulation still producing actions."""
from types import SimpleNamespace

import pytest

from app.services.simulation_runner import (
    RunnerStatus, SimulationRunner as Runner, SimulationRunState, ZepGraphMemoryManager,
)


@pytest.mark.parametrize(
    "fault, expected",
    [(None, RunnerStatus.COMPLETED), ("missing_end", RunnerStatus.FAILED),
     ("bad_tail", RunnerStatus.FAILED), ("drain", RunnerStatus.FAILED),
     ("exit", RunnerStatus.FAILED), ("manual", RunnerStatus.STOPPED)],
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
        "_manual_stop_requests": {sid} if fault == "manual" else set(),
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
            if fault == "bad_tail":
                stream.write('{"agent_')
        return True

    def drain(_):
        drained.append(state.runner_status)
        if fault == "drain":
            raise RuntimeError("receipt missing")
        if fault == "exit":
            process.returncode = 1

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
    assert sid not in Runner._processes
