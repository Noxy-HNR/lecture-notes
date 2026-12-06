"""Battery batching's transcription worker process (src/transcribe_worker.py).

Every worker here is a real child process running the real worker loop, but around a fake
backend (tests/fake_transcribe_child.py, set up in conftest.py): nothing loads the model or
touches CUDA. RAM readings are injected, so the tests don't depend on this PC's free memory."""
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import batching
import main
import transcribe
import transcribe_worker
from fake_asr import DecoderModel
from test_battery_batching import Clock

SR = 16000
GIB = 2**30


def speech(seconds, level=0.1):
    return np.full(int(seconds * SR), level, dtype=np.float32)


def make_child(tmp_path, ram=8 * GIB, **env):
    return transcribe_worker.ChildTranscriber(
        env={key: str(value) for key, value in env.items()}, available_ram=lambda: ram,
        speaking_level=transcribe.SpeakingLevel(), log_path=tmp_path / "worker.log",
        load_timeout=30, window_timeout=(30, 0), exit_timeout=10)


@pytest.fixture(autouse=True)
def no_worker_left_running():
    yield
    with transcribe_worker._children_lock:
        alive = [p for p in transcribe_worker._children if p.poll() is None]
    for process in alive:
        process.kill()
    assert not alive, "a test left a transcription worker process running"


def gone(process, seconds=10):
    try:
        process.wait(timeout=seconds)
        return True
    except subprocess.TimeoutExpired:
        return False


# --- the protocol ---------------------------------------------------------------------------

def test_a_worker_loads_transcribes_in_order_and_exits(tmp_path):
    child = make_child(tmp_path)
    assert child.start() is True
    assert (child.backend, child.device_desc) == ("cohere-transcribe", "fake/bf16")
    assert isinstance(child.load_seconds, float)
    assert child.start() is False  # already running: nothing new starts
    process = child.process

    assert child.transcribe(speech(1)) == [{"text": "window 1", "start": 0.0, "end": 1.0}]
    assert child.transcribe(speech(0.5)) == [{"text": "window 2", "start": 0.0, "end": 0.5}]
    assert child.generated_tokens == 20  # per-window increases, added up here

    child.stop()
    assert gone(process, 1) and not child.alive and child.spawns == 1
    with pytest.raises(transcribe_worker.WorkerLost):
        child.transcribe(speech(1))  # never starts a worker by itself


def test_stray_output_cannot_break_the_protocol(tmp_path):
    """Libraries print; the worker sends everything but protocol lines to its log."""
    child = make_child(tmp_path, FAKE_CHILD_NOISE=1)
    child.start()
    assert child.transcribe(speech(1))[0]["text"] == "window 1"
    child.stop()
    log = (tmp_path / "worker.log").read_text(encoding="utf-8")
    assert "stray print while loading" in log and "stray native write while window 1" in log


def test_a_window_that_fails_in_the_worker_is_an_ordinary_failure(tmp_path):
    child = make_child(tmp_path, FAKE_CHILD_FAIL_ON=1)
    child.start()
    with pytest.raises(RuntimeError, match="illegal memory access") as raised:
        child.transcribe(speech(1))
    assert not isinstance(raised.value, transcribe_worker.WorkerLost)
    assert child.alive and child.transcribe(speech(1))[0]["text"] == "window 1"
    child.stop()


def test_a_crashed_worker_raises_worker_lost(tmp_path):
    child = make_child(tmp_path, FAKE_CHILD_CRASH_ON=1)
    child.start()
    process = child.process
    with pytest.raises(transcribe_worker.WorkerLost, match="exited"):
        child.transcribe(speech(1))
    assert gone(process, 1) and not child.alive


def test_a_hung_worker_is_killed_at_its_hard_timeout(tmp_path):
    child = make_child(tmp_path, FAKE_CHILD_HANG_ON=1)
    child.window_timeout = (1.0, 0.0)
    child.start()
    process = child.process
    began = time.monotonic()
    with pytest.raises(transcribe_worker.WorkerLost, match="no answer within 1s"):
        child.transcribe(speech(1))
    assert time.monotonic() - began < 10
    assert gone(process, 1) and not child.alive


@pytest.mark.parametrize("how, error, match", [
    ("memory", MemoryError, "Insufficient RAM"),
    ("fail", RuntimeError, "model files not found"),
    ("crash", RuntimeError, "exited while loading"),
    ("hang", RuntimeError, "no answer within 1s while loading"),
])
def test_a_failed_load_raises_and_leaves_no_worker(tmp_path, how, error, match):
    child = make_child(tmp_path, FAKE_CHILD_LOAD=how)
    child.load_timeout = 1.0
    with pytest.raises(error, match=match):
        child.start()
    assert not child.alive and child.process is None


def test_too_little_ram_never_starts_a_worker(tmp_path):
    child = make_child(tmp_path, ram=2 * GIB)
    child.ram_needed = 3 * GIB
    with pytest.raises(MemoryError, match="2.0 GB RAM available"):
        child.start()
    assert child.spawns == 0


def test_no_worker_starts_while_an_earlier_one_is_still_running(tmp_path):
    """AGENTS.md: a second model process while one is stuck is what crashed this PC."""
    first, second = make_child(tmp_path), make_child(tmp_path)
    first.start()
    with pytest.raises(RuntimeError, match="still exiting"):
        second.start()
    assert second.spawns == 0
    first.stop()
    assert second.start() is True
    second.stop()


def test_the_ram_watchdog_stops_a_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe_worker, "WATCHDOG_POLL_SECONDS", 0.05)
    ram = {"bytes": 8 * GIB}
    child = make_child(tmp_path)
    child._available_ram = lambda: ram["bytes"]
    child.watchdog_seconds = 0.2
    child.start()
    process = child.process
    ram["bytes"] = int(0.5 * GIB)
    assert gone(process, 10)
    with pytest.raises(transcribe_worker.WorkerLost, match="available RAM stayed under 0.8 GB") as raised:
        child.transcribe(speech(1))
    assert raised.value.memory is True


def test_the_speaking_level_goes_out_with_each_window_and_comes_back(tmp_path):
    child = make_child(tmp_path, FAKE_CHILD_MODE="decoder")
    child._speaking_level.levels.extend([0.2, 0.2])
    child.start()
    child.transcribe(speech(4, level=0.1))
    child.stop()
    assert list(child._speaking_level.levels) == [0.2, 0.2, pytest.approx(0.1)]

    child.start()  # a new process starts from what the last one learned
    child.transcribe(speech(4, level=0.3))
    child.stop()
    assert list(child._speaking_level.levels) == [0.2, 0.2, pytest.approx(0.1), pytest.approx(0.3)]


# --- battery batching with worker processes -------------------------------------------------

def rig(tmp_path, *, scheduler_ram=8 * GIB, max_deferrals=3, **env):
    """The recorder's own pieces: a TranscriptionWorker whose transcriber calls a worker
    process, behind a BatchScheduler that starts and stops it."""
    child = make_child(tmp_path, **env)
    results = []
    worker = main.TranscriptionWorker(
        main.RollingTranscriber(child.transcribe),
        lambda chunk, segments, seconds: results.append((round(len(chunk) / SR, 2), [s["text"] for s in segments])),
        failure_path=tmp_path / "lecture.failed.json")
    clock = Clock()
    scheduler = batching.BatchScheduler(
        worker, 10, ledger_path=tmp_path / "lecture.queued.json", notify=lambda level, message: None,
        available_ram=lambda: scheduler_ram, clock=clock, wall=lambda: 1_800_000_000.0 + clock(),
        max_deferrals=max_deferrals, load=child.start, unload=child.stop)
    return SimpleNamespace(child=child, worker=worker, scheduler=scheduler, clock=clock, results=results,
                           ledger=tmp_path / "lecture.queued.json", failed=tmp_path / "lecture.failed.json")


def run_due(r):
    r.clock.now = r.scheduler.next_due
    r.scheduler.tick()
    r.worker.wait_idle()


def test_each_batch_runs_in_a_worker_that_exits_afterwards(tmp_path):
    r = rig(tmp_path)
    r.scheduler.submit(speech(2))
    r.scheduler.submit(speech(0.5, level=0.0))  # silence: the recorder's gate skips it, as today
    r.scheduler.submit(speech(1))
    run_due(r)
    assert r.results == [(2.0, ["window 1"]), (0.5, []), (1.0, ["window 2"])]
    assert not r.child.alive and r.child.spawns == 1
    assert not r.ledger.exists() and r.scheduler.batches == 1

    r.scheduler.submit(speech(1))
    run_due(r)
    assert r.results[-1] == (1.0, ["window 1"])  # a fresh worker process
    assert r.child.spawns == 2 and not r.child.alive


def test_a_worker_lost_mid_batch_puts_the_rest_back_in_the_queue(tmp_path):
    r = rig(tmp_path, FAKE_CHILD_CRASH_ONCE=tmp_path / "crashed", FAKE_CHILD_CRASH_ONCE_ON=2)
    for seconds in (2, 1, 1.5):
        r.scheduler.submit(speech(seconds))
    first_due = r.scheduler.next_due
    run_due(r)

    assert r.results == [(2.0, ["window 1"])]
    assert r.scheduler.queued_windows() == 2 and not r.scheduler.in_flight
    assert json.loads(r.ledger.read_text(encoding="utf-8"))["windows"] == [
        {"offset_frames": 2 * SR, "frames": SR}, {"offset_frames": 3 * SR, "frames": int(1.5 * SR)}]
    assert r.worker.failures == [] and not r.failed.exists()  # nothing written off
    assert r.scheduler.deferrals == 1 and r.scheduler.batches == 0
    assert "transcription worker was lost" in r.scheduler.note
    assert r.scheduler.next_due == pytest.approx(first_due + 600)
    assert not r.child.alive

    run_due(r)  # the next interval picks up where the lost worker stopped, in order
    assert [length for length, _ in r.results] == [2.0, 1.0, 1.5]
    assert r.scheduler.queued_windows() == 0 and not r.ledger.exists()
    assert r.scheduler.deferrals == 0


def test_a_hung_worker_keeps_its_windows_queued(tmp_path):
    r = rig(tmp_path, FAKE_CHILD_HANG_ON=1)
    r.child.window_timeout = (1.0, 0.0)
    r.scheduler.submit(speech(1))
    run_due(r)
    assert r.results == [] and r.scheduler.queued_windows() == 1 and not r.child.alive

    r.child.env = {}  # the next worker answers
    run_due(r)
    assert r.results == [(1.0, ["window 1"])]


def test_a_window_that_loses_the_worker_twice_goes_to_the_failure_ledger(tmp_path):
    r = rig(tmp_path, FAKE_CHILD_CRASH_SECONDS=1.5)
    for seconds in (1, 1.5, 2):
        r.scheduler.submit(speech(seconds))
    run_due(r)
    assert r.results == [(1.0, ["window 1"])] and r.scheduler.queued_windows() == 2
    run_due(r)  # lost on the same window again: it is written off, the rest go on
    assert r.scheduler.queued_windows() == 1
    assert [entry["offset_frames"] for entry in r.worker.failures] == [SR]
    assert json.loads(r.failed.read_text(encoding="utf-8"))[0]["frames"] == int(1.5 * SR)
    assert "listed for --resume" in r.scheduler.note
    r.scheduler.tick()  # asked for at once, not a whole interval later
    r.worker.wait_idle()
    assert [length for length, _ in r.results] == [1.0, 2.0]
    assert r.scheduler.queued_windows() == 0


def test_save_and_stop_transcribe_the_queue_in_a_worker(tmp_path):
    r = rig(tmp_path)
    r.scheduler.submit(speech(2))
    saved = []
    r.scheduler.after_pending(lambda: saved.append(len(r.results)))
    r.worker.wait_idle()
    assert saved == [1] and not r.child.alive

    r.scheduler.submit(speech(1))
    assert r.scheduler.finish(sleep=lambda s: None) == 0
    assert [length for length, _ in r.results] == [2.0, 1.0]
    assert not r.child.alive and not r.ledger.exists()


def test_stop_retries_a_lost_worker_before_leaving_windows_for_resume(tmp_path):
    r = rig(tmp_path, FAKE_CHILD_CRASH_ONCE=tmp_path / "crashed")
    r.scheduler.submit(speech(2))
    assert r.scheduler.finish(sleep=lambda s: None) == 0
    assert r.results == [(2.0, ["window 1"])] and not r.child.alive


def test_kept_loaded_mode_keeps_one_worker_running(tmp_path):
    r = rig(tmp_path, scheduler_ram=GIB, max_deferrals=1)
    r.scheduler.submit(speech(1))
    run_due(r)  # postponed once: falls back to keeping the model loaded, in one worker
    assert r.scheduler.mode == "kept_loaded" and r.results == [(1.0, ["window 1"])]
    assert r.child.alive
    for seconds in (2, 0.5):
        r.scheduler.submit(speech(seconds))
        r.worker.wait_idle()
    assert r.results[1:] == [(2.0, ["window 2"]), (0.5, ["window 3"])]  # same worker, no reloads
    assert r.child.spawns == 1 and r.scheduler.batches == 1

    process = r.child.process
    assert r.scheduler.finish(sleep=lambda s: None) == 0
    assert gone(process, 1) and not r.child.alive


def test_kept_loaded_mode_requeues_a_window_when_the_worker_dies(tmp_path):
    r = rig(tmp_path, scheduler_ram=GIB, max_deferrals=1, FAKE_CHILD_CRASH_ON=2)
    r.scheduler.submit(speech(1))
    run_due(r)
    r.scheduler.submit(speech(2))
    r.worker.wait_idle()
    assert r.results == [(1.0, ["window 1"])] and r.scheduler.queued_windows() == 1
    assert r.scheduler.next_due == pytest.approx(r.clock.now + batching.KEPT_LOADED_RETRY_SECONDS)
    run_due(r)  # a minute later, a new worker
    assert r.results[-1] == (2.0, ["window 1"]) and r.child.spawns == 2
    r.scheduler.finish(sleep=lambda s: None)


def lecture_windows():
    """Short windows with real-looking signal: 4 s pieces of speech at several levels, and one
    quiet piece the model calls "Thank you." Whether that piece is dropped depends on the
    speaking level learned from the earlier windows (see transcribe.SpeakingLevel)."""
    rng = np.random.default_rng(7)

    def piece(level):
        return (level + rng.normal(0, 0.01, 4 * SR)).astype(np.float32)

    return [np.concatenate([piece(0.10), piece(0.10)]),
            np.concatenate([piece(0.12), piece(0.11)]),
            np.concatenate([piece(0.03), piece(0.10)])]  # quiet: 0.03 is under 0.4 x 0.1


def test_worker_output_matches_the_in_process_path_across_batches(tmp_path, monkeypatch):
    """The same windows through the in-process model and through two worker processes (one
    per batch) give identical segments, guard counts and speaking level."""
    windows = lecture_windows()
    model = DecoderModel()
    monkeypatch.setattr(transcribe, "_load_backend", lambda: model)
    transcribe.unload_model()
    transcribe.speaking_level.reset()
    direct = []
    worker = main.TranscriptionWorker(main.RollingTranscriber(),
                                      lambda chunk, segments, seconds: direct.append(segments))
    for window in windows:
        worker.submit(window)
    worker.wait_idle()
    direct_levels = list(transcribe.speaking_level.levels)
    transcribe.unload_model()
    transcribe.speaking_level.reset()

    r = rig(tmp_path, FAKE_CHILD_MODE="decoder")
    batched = []
    r.worker._on_result = lambda chunk, segments, seconds: batched.append(segments)
    r.scheduler.submit(windows[0])
    r.scheduler.submit(windows[1])
    run_due(r)
    r.scheduler.submit(windows[2])
    run_due(r)

    assert r.child.spawns == 2  # the quiet piece was judged by a fresh worker process
    assert batched == direct
    assert [s["text"] for s in direct[2]] == [f"the lecturer explains point {direct[2][0]['text'].split()[4]} of the topic"]
    assert model.silent_pieces == 1  # the quiet "Thank you." was dropped...
    assert r.child.silent_pieces == 1 and r.child.generated_tokens == model.generated_tokens
    assert list(r.child._speaking_level.levels) == direct_levels  # ...because the level carried over


# --- the recorder never loads the model itself while batching ---------------------------------

def test_importing_the_recorder_does_not_import_torch():
    src = Path(__file__).resolve().parents[1] / "src"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import main, batching, transcribe_worker; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code, str(src)], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stderr


def test_the_menu_skips_the_torch_import_when_batching_is_on(monkeypatch):
    imports = []
    monkeypatch.setattr(transcribe, "start_dependency_preparation", lambda: imports.append(1))
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    args = SimpleNamespace(source=None, formatting=None, battery_batching="10")
    assert main.choose_action(args) == "record" and imports == []
    args.battery_batching = "0"
    assert main.choose_action(args) == "record" and imports == [1]


def test_the_startup_check_loads_the_model_in_a_worker(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "STARTUP_TIMING_LOG", tmp_path / "startup_timings.jsonl")
    monkeypatch.setattr(main, "_check_audio_device", lambda source, capture=None: (False, "  audio ok"))
    monkeypatch.setattr(main, "_check_disk_space", lambda: None)
    monkeypatch.setattr(main.mic_mute, "check_and_unmute", lambda: "ok")
    in_process = []
    monkeypatch.setattr(transcribe, "get_model", lambda: in_process.append(1))
    monkeypatch.setattr(transcribe, "device_info", lambda: in_process.append(1))
    child = make_child(tmp_path)

    assert main.PreflightRunner(child).finish("mic", "heuristic") is True
    assert "Transcription model OK (cohere-transcribe, fake/bf16; loaded in" in capsys.readouterr().out
    assert in_process == [] and not child.alive and child.spawns == 1
    entry = json.loads((tmp_path / "startup_timings.jsonl").read_text(encoding="utf-8"))
    assert entry["ok"] is True and entry["runtime"] == "fake/bf16 (worker process)"


def test_the_startup_check_in_a_worker_blocks_recording_when_the_model_cannot_load(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_LOAD_RETRY_SECONDS", 0)
    child = make_child(tmp_path, FAKE_CHILD_LOAD="memory")
    blocks, message = main._check_transcription_model_in_child(child)
    assert blocks and "Insufficient RAM" in message
    assert child.spawns == main.MODEL_LOAD_ATTEMPTS and not child.alive  # a shortage is retried
    child = make_child(tmp_path, FAKE_CHILD_LOAD="fail")
    blocks, message = main._check_transcription_model_in_child(child)
    assert blocks and "model files not found" in message and child.spawns == 1


def test_the_worker_process_is_the_interpreter_itself_not_a_venv_launcher(tmp_path):
    """A venv's python.exe on Windows starts the real interpreter as a second process; the
    worker must be the process that loads the model, so its timeout, kill and RAM watchdog
    act on the right one."""
    child = make_child(tmp_path)
    child.start()
    try:
        out = subprocess.run(["tasklist", "/FI", f"PPID eq {child.process.pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=30).stdout
        assert "python" not in out.lower()  # it started no interpreter of its own
        assert child.transcribe(speech(1))[0]["text"] == "window 1"
    finally:
        child.stop()
