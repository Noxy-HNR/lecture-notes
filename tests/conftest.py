"""Keeps every test away from the real recorder's live files.

The recorder and dashboard talk through state/status.json and state/command.json, and
TranscriptionWorker appends timings under state/. A per-test monkeypatch isn't enough on
its own: a background thread a test forgot to stop (e.g. a telemetry heartbeat) keeps
running after monkeypatch restores the real paths, and would then write fake status into
a live recording's dashboard. These paths are pointed at a temp folder once for the whole
run and deliberately never restored. Tests can still monkeypatch them further.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

import performance
import telemetry


@pytest.fixture(scope="session", autouse=True)
def isolate_live_state_files(tmp_path_factory):
    state = tmp_path_factory.mktemp("isolated_state")
    telemetry.STATE_DIR = state
    telemetry.STATUS_PATH = state / "status.json"
    telemetry.COMMAND_PATH = state / "command.json"
    performance.PATH = state / "timings.jsonl"
    # Installed optional assets must not turn mocked recorder tests into GPU jobs.
    import alignment
    alignment.available = lambda: False
    import native_speech
    native_speech.available = lambda: False
    import vocabulary_retry
    vocabulary_retry.available = lambda: False
    # A recorder test that fails preflight on purpose wrote its reason into the real
    # state/startup_failures.log, next to genuine failures.
    import main
    main.STARTUP_FAILURE_LOG = state / "startup_failures.log"
    main.STARTUP_TIMING_LOG = state / "startup_timings.jsonl"
    # The audio source and formatting remembered between launches: never the real file.
    main.LAST_CHOICES_PATH = state / "recorder_choices.json"
    # The TypeSafe key saved on the Diagnostics page: tests must never read or overwrite it.
    import jev
    jev.KEY_PATH = state / "jev_key.dat"
    import batching  # battery batching is saved in the same file
    batching.CHOICES_PATH = main.LAST_CHOICES_PATH
    os.environ.pop(batching.ENV_VAR, None)  # a developer's own setting must not batch the tests
    # The recorder loads its model at the menu when schedule.json says a class is on. Left on,
    # running the tests during class hours would load the real model onto the GPU.
    main.PRELOAD_MODEL_AT_MENU = False
    os.environ["LECTURE_NOTES_PRELOAD_AT_MENU"] = "0"  # recorders started as subprocesses too
    # The end of a recorded session starts a background cleanup (repair.py) and the dashboard
    # starts one on launch; from a test either would run against the real notes and state.
    import repair
    repair.STATE_DIR = state
    repair.JOB_PATH = state / "repair_job.json"
    repair.MEMORY_PATH = state / "repair_memory.json"
    repair._spawn_detached = lambda extra: None
    import archive
    archive.STATE_DIR = state
    # Every lecture's capture gaps, kept for comparing lectures: never fake ones from a test.
    import capture_gaps
    capture_gaps.LOG_PATH = state / "capture_gaps.jsonl"
    import dashboard
    dashboard.start_auto_repair = lambda: None
    # Recorder tests start a real lid watch on this laptop. Nothing may change the real lid-close
    # setting, sleep, hibernate or shut down: powercfg and the power calls are replaced for the
    # whole run with fakes that refuse (tests that need them set their own).
    import lid_override
    lid_override.STATE_PATH = state / "lid_override.json"
    lid_override.run = lambda args: (1, "powercfg is disabled in tests")
    lid_override.suspend = lambda hibernate: pytest.fail("a test tried to sleep the PC")
    lid_override.shut_down = lambda: pytest.fail("a test tried to shut down the PC")
    lid_override.hibernate_available = lambda: False
    # Battery batching transcribes in a worker process. From a test that must never be the real
    # one, which would load the model onto the GPU: every worker is tests/fake_transcribe_child.py,
    # which runs the real worker loop around a fake backend. Its log stays out of state/ too.
    import transcribe_worker
    fake_child = Path(__file__).resolve().parent / "fake_transcribe_child.py"
    transcribe_worker.default_command = lambda: [transcribe_worker.interpreter()[0], "-B", str(fake_child)]
    transcribe_worker.LOG_PATH = state / "transcribe_worker.log"
    yield


@pytest.fixture(autouse=True)
def forget_recorder_choices():
    """A test that answers the audio-source prompt must not change what the next test is asked."""
    import main
    main.LAST_CHOICES_PATH.unlink(missing_ok=True)
    yield
