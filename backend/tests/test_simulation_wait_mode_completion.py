"""Completion of simulations whose subprocess stays alive in wait-for-commands mode.

After its rounds, the OASIS subprocess keeps the environment alive to serve
interviews (Step 5 and the report agent), so the monitor must not wait for the
process to exit before publishing COMPLETED.
"""

import json

import pytest

from app.services import simulation_runner as runner_module
from app.services.simulation_runner import (
    RunnerStatus,
    SimulationRunState,
    SimulationRunner,
)


SIMULATION_END = '{"event_type":"simulation_end","total_rounds":1,"total_actions":0}\n'


def _write_end_events(run_dir, simulation_id):
    for platform in ("twitter", "reddit"):
        platform_dir = run_dir / simulation_id / platform
        platform_dir.mkdir(parents=True, exist_ok=True)
        (platform_dir / "actions.jsonl").write_text(SIMULATION_END, encoding="utf-8")


def _clear(simulation_id):
    for registry in (
        SimulationRunner._run_states,
        SimulationRunner._processes,
        SimulationRunner._monitor_threads,
        SimulationRunner._action_queues,
        SimulationRunner._stdout_files,
        SimulationRunner._stderr_files,
        SimulationRunner._graph_memory_enabled,
    ):
        registry.pop(simulation_id, None)
    SimulationRunner._manual_stop_requests.discard(simulation_id)


@pytest.fixture
def runner_env(monkeypatch, tmp_path):
    run_dir = tmp_path / "runs"
    run_dir.mkdir()
    synced = []
    drained = []
    monkeypatch.setattr(SimulationRunner, "RUN_STATE_DIR", str(run_dir))
    monkeypatch.setattr(runner_module.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        SimulationRunner,
        "_sync_simulation_status",
        classmethod(lambda _cls, _sim_id, status, *_a, **_k: synced.append(status)),
    )
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "stop_updater",
        classmethod(lambda _cls, sim_id: drained.append(sim_id)),
    )
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _sim_id: None),
    )
    return run_dir, synced, drained


class WaitingProcess:
    """A subprocess that stays alive until told to exit."""

    pid = 4321

    def __init__(self, exit_code=0):
        self.exit_code = exit_code
        self.returncode = None
        self.alive_polls = 0

    def exit(self):
        self.returncode = self.exit_code

    def poll(self):
        if self.returncode is None:
            self.alive_polls += 1
        return self.returncode


def test_monitor_publishes_completed_while_process_waits_for_commands(runner_env):
    run_dir, synced, drained = runner_env
    simulation_id = "sim-wait-complete"
    _write_end_events(run_dir, simulation_id)
    state = SimulationRunState(
        simulation_id=simulation_id,
        runner_status=RunnerStatus.RUNNING,
        twitter_running=True,
        reddit_running=True,
    )
    # SIGTERM from a later close/stop must not rewrite the published result.
    process = WaitingProcess(exit_code=-15)
    observed_while_alive = []
    original_poll = process.poll

    def poll():
        result = original_poll()
        if result is None:
            observed_while_alive.append(state.runner_status)
            # Exit once COMPLETED is visible, or after a bounded wait so a
            # regression fails instead of hanging forever.
            if state.runner_status == RunnerStatus.COMPLETED or process.alive_polls > 5:
                process.exit()
                return process.returncode
        return result

    process.poll = poll
    SimulationRunner._run_states[simulation_id] = state
    SimulationRunner._processes[simulation_id] = process
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    try:
        SimulationRunner._monitor_simulation(simulation_id)

        assert RunnerStatus.COMPLETED in observed_while_alive
        assert drained == [simulation_id]
        assert synced == [RunnerStatus.STOPPING, RunnerStatus.COMPLETED]
        assert state.runner_status == RunnerStatus.COMPLETED
        assert state.error is None
        assert state.twitter_running is False and state.reddit_running is False
        persisted = json.loads(
            (run_dir / simulation_id / "run_state.json").read_text(encoding="utf-8")
        )
        assert persisted["runner_status"] == "completed"
        assert simulation_id not in SimulationRunner._processes
    finally:
        _clear(simulation_id)


def test_early_completion_surfaces_graph_drain_failure(runner_env, monkeypatch):
    run_dir, synced, _drained = runner_env
    simulation_id = "sim-wait-drain-fail"
    _write_end_events(run_dir, simulation_id)
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "stop_updater",
        classmethod(
            lambda _cls, _sim_id: (_ for _ in ()).throw(RuntimeError("zep down"))
        ),
    )
    state = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.RUNNING
    )
    process = WaitingProcess()
    original_poll = process.poll

    def poll():
        if state.runner_status == RunnerStatus.FAILED or process.alive_polls > 5:
            process.exit()
        return original_poll()

    process.poll = poll
    SimulationRunner._run_states[simulation_id] = state
    SimulationRunner._processes[simulation_id] = process
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    try:
        SimulationRunner._monitor_simulation(simulation_id)

        assert state.runner_status == RunnerStatus.FAILED
        assert "zep down" in state.error
        assert synced == [RunnerStatus.STOPPING, RunnerStatus.FAILED]
    finally:
        _clear(simulation_id)


def test_monitor_still_completes_when_process_exits_on_its_own(runner_env):
    run_dir, synced, drained = runner_env
    simulation_id = "sim-exit-complete"
    _write_end_events(run_dir, simulation_id)
    state = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.RUNNING
    )
    process = WaitingProcess(exit_code=0)
    process.exit()
    SimulationRunner._run_states[simulation_id] = state
    SimulationRunner._processes[simulation_id] = process
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    try:
        SimulationRunner._monitor_simulation(simulation_id)

        assert state.runner_status == RunnerStatus.COMPLETED
        assert drained == [simulation_id]
        assert synced == [RunnerStatus.STOPPING, RunnerStatus.COMPLETED]
    finally:
        _clear(simulation_id)


def _idle_completed_simulation(simulation_id, monkeypatch, events):
    state = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.COMPLETED
    )
    process = WaitingProcess()
    SimulationRunner._run_states[simulation_id] = state
    SimulationRunner._processes[simulation_id] = process

    def terminate(_cls, target, sim_id, *_args, **_kwargs):
        events.append(("terminate", sim_id))
        target.exit()

    monkeypatch.setattr(SimulationRunner, "_terminate_process", classmethod(terminate))
    return state, process


def test_stop_releases_idle_environment_and_keeps_completed(runner_env, monkeypatch):
    simulation_id = "sim-idle-stop"
    events = []
    state, process = _idle_completed_simulation(simulation_id, monkeypatch, events)

    try:
        result = SimulationRunner.stop_simulation(simulation_id)

        assert events == [("terminate", simulation_id)]
        assert process.poll() == 0
        assert result.runner_status == RunnerStatus.COMPLETED
        assert simulation_id not in SimulationRunner._manual_stop_requests
    finally:
        _clear(simulation_id)


def test_stop_still_rejects_completed_simulation_without_process(runner_env):
    simulation_id = "sim-done-no-process"
    SimulationRunner._run_states[simulation_id] = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.COMPLETED
    )

    try:
        with pytest.raises(ValueError, match="模拟未在运行"):
            SimulationRunner.stop_simulation(simulation_id)
    finally:
        _clear(simulation_id)


def test_cleanup_logs_releases_idle_environment_first(runner_env, monkeypatch):
    run_dir, _synced, _drained = runner_env
    simulation_id = "sim-idle-cleanup"
    events = []
    _idle_completed_simulation(simulation_id, monkeypatch, events)
    log_file = run_dir / simulation_id / "simulation.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_text("old", encoding="utf-8")

    try:
        result = SimulationRunner.cleanup_simulation_logs(simulation_id)

        assert result["success"] is True
        assert events == [("terminate", simulation_id)]
        assert not log_file.exists()
    finally:
        _clear(simulation_id)


def test_start_releases_idle_environment_before_spawning(runner_env, monkeypatch, tmp_path):
    run_dir, _synced, _drained = runner_env
    simulation_id = "sim-idle-restart"
    events = []
    _idle_completed_simulation(simulation_id, monkeypatch, events)
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "run_twitter_simulation.py").write_text("pass\n", encoding="utf-8")
    (run_dir / simulation_id).mkdir(parents=True, exist_ok=True)
    (run_dir / simulation_id / "simulation_config.json").write_text(
        json.dumps({"time_config": {"total_simulation_hours": 1, "minutes_per_round": 60}}),
        encoding="utf-8",
    )

    class IdleThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    def spawn(*_args, **_kwargs):
        events.append(("spawn", simulation_id))
        return WaitingProcess()

    monkeypatch.setattr(SimulationRunner, "SCRIPTS_DIR", str(scripts_dir))
    monkeypatch.setattr(runner_module.subprocess, "Popen", spawn)
    monkeypatch.setattr(runner_module.threading, "Thread", IdleThread)

    try:
        state = SimulationRunner.start_simulation(
            simulation_id, platform="twitter", enable_graph_memory_update=False
        )

        assert events == [("terminate", simulation_id), ("spawn", simulation_id)]
        assert state.runner_status == RunnerStatus.RUNNING
    finally:
        stdout = SimulationRunner._stdout_files.get(simulation_id)
        if stdout:
            stdout.close()
        _clear(simulation_id)


def test_release_waits_for_monitor_after_process_exited(runner_env):
    simulation_id = "sim-dead-process-live-monitor"
    SimulationRunner._run_states[simulation_id] = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.COMPLETED
    )
    process = WaitingProcess()
    process.exit()
    joined = []

    class Monitor:
        alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            joined.append(timeout)
            self.alive = False

    SimulationRunner._processes[simulation_id] = process
    SimulationRunner._monitor_threads[simulation_id] = Monitor()

    try:
        assert SimulationRunner.release_idle_environment(simulation_id) is True
        assert joined == [30.0]
    finally:
        _clear(simulation_id)


def test_stale_monitor_never_finalizes_or_releases_a_newer_run(runner_env):
    run_dir, synced, drained = runner_env
    simulation_id = "sim-stale-monitor"
    _write_end_events(run_dir, simulation_id)
    old_process = WaitingProcess(exit_code=-15)
    old_process.exit()
    new_process = WaitingProcess()
    new_state = SimulationRunState(
        simulation_id=simulation_id, runner_status=RunnerStatus.RUNNING
    )
    new_monitor = object()
    SimulationRunner._run_states[simulation_id] = new_state
    SimulationRunner._processes[simulation_id] = old_process
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    original_poll = old_process.poll

    def poll():
        # The restart registers the new run right after the old process exits.
        SimulationRunner._processes[simulation_id] = new_process
        SimulationRunner._monitor_threads[simulation_id] = new_monitor
        return original_poll()

    old_process.poll = poll

    try:
        SimulationRunner._monitor_simulation(simulation_id)

        assert new_state.runner_status == RunnerStatus.RUNNING
        assert SimulationRunner._processes[simulation_id] is new_process
        assert SimulationRunner._monitor_threads[simulation_id] is new_monitor
        assert SimulationRunner._graph_memory_enabled[simulation_id] is True
        assert drained == [] and synced == []
    finally:
        _clear(simulation_id)


def test_cleanup_logs_releases_failed_run_still_waiting(runner_env, monkeypatch):
    simulation_id = "sim-failed-waiting-cleanup"
    events = []
    state, process = _idle_completed_simulation(simulation_id, monkeypatch, events)
    state.runner_status = RunnerStatus.FAILED

    try:
        result = SimulationRunner.cleanup_simulation_logs(simulation_id)

        assert result["success"] is True
        assert events == [("terminate", simulation_id)]
        assert process.poll() == 0
    finally:
        _clear(simulation_id)


def test_stop_releases_failed_run_then_retries_pending_drain(runner_env, monkeypatch):
    _run_dir, _synced, drained = runner_env
    simulation_id = "sim-failed-waiting-stop"
    events = []
    state, process = _idle_completed_simulation(simulation_id, monkeypatch, events)
    state.runner_status = RunnerStatus.FAILED
    monkeypatch.setattr(
        runner_module.ZepGraphMemoryManager,
        "get_updater",
        classmethod(lambda _cls, _sim_id: object()),
    )
    SimulationRunner._graph_memory_enabled[simulation_id] = True

    try:
        SimulationRunner.stop_simulation(simulation_id)

        assert events == [("terminate", simulation_id)]
        assert process.poll() == 0
        assert drained == [simulation_id]
    finally:
        _clear(simulation_id)
