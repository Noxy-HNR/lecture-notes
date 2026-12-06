"""Battery batching (src/batching.py): windows queue up, a batch loads the model, transcribes
them in order and unloads it again. Every model here is a fake (see conftest.py); nothing
touches CUDA. The scheduler tests below load the fake in-process; the recorder tests run it in
fake worker processes, as the recorder does (see test_transcribe_worker.py for the worker itself). The clock and the RAM reading are injected, so no test waits for real minutes."""
import json
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import audio
import batching
import main
import telemetry
import transcribe
import transcribe_worker

from test_shutdown_controls import FakeModel, recorder  # noqa: F401 - recorder is a fixture

SR = audio.SAMPLE_RATE
GIB = 2**30


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Loads:
    """Counts loads and unloads of the fake backend; can fail the next load."""

    def __init__(self, monkeypatch):
        self.model = FakeModel()
        self.loads = 0
        self.fail = None
        transcribe.unload_model()

        def load_backend():
            if self.fail:
                raise self.fail
            self.loads += 1
            return self.model

        monkeypatch.setattr(transcribe, "_load_backend", load_backend)


@pytest.fixture
def loads(monkeypatch):
    tracker = Loads(monkeypatch)
    yield tracker
    transcribe.unload_model()


def speech(seconds, level=0.1):
    return np.full(int(seconds * SR), level, dtype=np.float32)


def make(tmp_path, *, ram=8 * GIB, minutes=10, max_deferrals=3):
    """A real TranscriptionWorker (audio held in memory) behind a scheduler with a fake clock."""
    results, notices = [], []
    worker = main.TranscriptionWorker(main.RollingTranscriber(),
                                      lambda chunk, segments, seconds: results.append(
                                          (round(len(chunk) / SR, 2), [s["text"] for s in segments])))
    clock = Clock()
    available = {"bytes": ram}
    scheduler = batching.BatchScheduler(
        worker, minutes, ledger_path=tmp_path / "lecture.queued.json",
        notify=lambda level, message: notices.append((level, message)),
        available_ram=lambda: available["bytes"], clock=clock, wall=lambda: 1_800_000_000.0 + clock(),
        max_deferrals=max_deferrals)
    return SimpleNamespace(worker=worker, scheduler=scheduler, clock=clock, results=results,
                           notices=notices, ram=available, ledger=tmp_path / "lecture.queued.json")


def run_due(rig):
    rig.clock.now = rig.scheduler.next_due
    rig.scheduler.tick()
    rig.worker.wait_idle()


# --- queueing and the batch itself ------------------------------------------------------

def test_finished_windows_are_queued_not_transcribed(tmp_path, loads):
    rig = make(tmp_path)
    for seconds in (2, 2, 1):
        rig.scheduler.submit(speech(seconds))
    rig.clock.now += 9 * 60
    rig.scheduler.tick()
    rig.worker.wait_idle()

    assert rig.results == [] and loads.loads == 0
    assert rig.scheduler.queued_windows() == 3
    ledger = json.loads(rig.ledger.read_text(encoding="utf-8"))
    assert ledger["windows"] == [{"offset_frames": 0, "frames": 2 * SR},
                                 {"offset_frames": 2 * SR, "frames": 2 * SR},
                                 {"offset_frames": 4 * SR, "frames": SR}]
    status = rig.scheduler.status()
    assert status["queued_windows"] == 3 and status["queued_seconds"] == 5
    assert status["next_batch_at"] == pytest.approx(1_800_000_000.0 + rig.scheduler.next_due)


def test_a_due_batch_loads_once_transcribes_in_order_and_unloads(tmp_path, loads):
    rig = make(tmp_path)
    rig.scheduler.submit(speech(2))
    rig.scheduler.submit(speech(0.5, level=0.0))   # silence: skipped by the gate, as today
    rig.scheduler.submit(speech(1))
    run_due(rig)

    assert rig.results == [(2.0, ["window 1"]), (0.5, []), (1.0, ["window 2"])]
    assert loads.model.calls == [2.0, 1.0]
    assert loads.loads == 1
    assert transcribe.loaded_model() is None          # unloaded: the GPU can power down
    assert not rig.ledger.exists()
    assert rig.scheduler.queued_windows() == 0
    assert rig.scheduler.last["windows"] == 3
    assert rig.notices[-1][0] == "info" and "Battery batch 1: model loaded in" in rig.notices[-1][1]
    # the next batch is a whole interval after this one
    assert rig.scheduler.next_due == pytest.approx(rig.clock.now + 600)


def test_start_unloads_the_model_the_startup_check_loaded(tmp_path, loads):
    transcribe.get_model()
    rig = make(tmp_path)
    rig.scheduler.start()
    rig.worker.wait_idle()
    assert transcribe.loaded_model() is None


def test_batched_output_matches_transcribing_each_window_at_once(tmp_path, loads):
    windows = [speech(2), speech(1.5), speech(0.5)]
    direct = []
    worker = main.TranscriptionWorker(main.RollingTranscriber(),
                                      lambda chunk, segments, seconds: direct.append(segments))
    for window in windows:
        worker.submit(window)
    worker.wait_idle()
    loads.model.calls.clear()

    rig = make(tmp_path)
    batched = []
    rig.worker._on_result = lambda chunk, segments, seconds: batched.append(segments)
    for window in windows:
        rig.scheduler.submit(window)
    run_due(rig)
    # FakeModel numbers its windows, so a second model starts again at "window 1".
    assert [[s["end"] for s in w] for w in batched] == [[s["end"] for s in w] for w in direct]
    assert len(batched) == len(direct) == 3


# --- RAM safety ---------------------------------------------------------------------------

def test_too_little_ram_postpones_the_load_and_keeps_the_windows(tmp_path, loads):
    rig = make(tmp_path, ram=int(1.2 * GIB))
    rig.scheduler.submit(speech(2))
    first_due = rig.scheduler.next_due
    run_due(rig)

    assert loads.loads == 0 and rig.results == []
    assert rig.scheduler.queued_windows() == 1 and rig.ledger.exists()
    assert rig.scheduler.deferrals == 1
    assert rig.scheduler.next_due == pytest.approx(first_due + 600)  # tries again next interval
    assert "1.2 GB available" in rig.scheduler.note
    assert rig.notices and rig.notices[-1][0] == "warning"

    rig.ram["bytes"] = 8 * GIB  # memory freed up: the next interval runs the whole backlog
    rig.scheduler.submit(speech(1))
    run_due(rig)
    assert [r[0] for r in rig.results] == [2.0, 1.0]
    assert rig.scheduler.deferrals == 0 and rig.scheduler.note == ""


def test_the_ram_check_needs_the_load_plus_a_1_gib_margin():
    assert batching.BatchScheduler(SimpleNamespace(), 10).ram_needed == batching.LOAD_RAM_BYTES + GIB
    # the same amount guards every worker process the recorder starts
    assert transcribe_worker.ChildTranscriber().ram_needed == batching.LOAD_RAM_BYTES + GIB


def test_after_three_postponed_batches_the_model_stays_loaded(tmp_path, loads):
    rig = make(tmp_path, ram=GIB)
    for _ in range(3):
        rig.scheduler.submit(speech(1))
        run_due(rig)

    assert rig.scheduler.mode == "kept_loaded"
    assert [r[0] for r in rig.results] == [1.0, 1.0, 1.0]   # the backlog went through
    assert transcribe.loaded_model() is not None             # and the model was not unloaded
    assert any("kept the model loaded" in message for _, message in rig.notices)
    assert rig.scheduler.status()["mode"] == "kept_loaded"

    rig.scheduler.submit(speech(2))   # from now on, every window right away, as without batching
    rig.worker.wait_idle()
    assert rig.results[-1][0] == 2.0 and loads.loads == 1


def test_a_failed_load_keeps_the_windows_and_never_raises(tmp_path, loads):
    rig = make(tmp_path)
    loads.fail = MemoryError("Insufficient RAM headroom after importing ASR dependencies")
    rig.scheduler.submit(speech(2))
    rig.scheduler.submit(speech(1))
    run_due(rig)

    assert rig.results == [] and rig.worker.failures == []
    assert rig.scheduler.queued_windows() == 2 and not rig.scheduler.in_flight
    assert "could not load" in rig.scheduler.note and rig.scheduler.deferrals == 1

    loads.fail = None
    run_due(rig)
    assert [r[0] for r in rig.results] == [2.0, 1.0]


def test_loads_and_unloads_never_overlap(tmp_path, monkeypatch, loads):
    """Both run on the one worker thread, so a load can't start while an unload is going."""
    events, active = [], {"unloading": False}
    real_unload = transcribe.unload_model

    def slow_unload():
        active["unloading"] = True
        events.append(("unload", threading.current_thread().name))
        threading.Event().wait(0.05)
        real_unload()
        active["unloading"] = False

    def checked_load():
        assert not active["unloading"], "a load started while an unload was still running"
        events.append(("load", threading.current_thread().name))
        transcribe.get_model()

    rig = make(tmp_path)
    rig.scheduler._unload, rig.scheduler._load = slow_unload, checked_load
    rig.scheduler.start()
    for _ in range(3):
        rig.scheduler.submit(speech(1))
        run_due(rig)
    assert [kind for kind, _ in events] == ["unload", "load", "unload", "load", "unload", "load", "unload"]
    assert {thread for _, thread in events} == {"transcription-worker"}


# --- Save and Stop ---------------------------------------------------------------------------

def test_save_transcribes_the_queue_first_then_saves(tmp_path, loads):
    rig = make(tmp_path)
    rig.scheduler.submit(speech(2))
    rig.scheduler.submit(speech(1))
    saved_after = []
    rig.scheduler.after_pending(lambda: saved_after.append(len(rig.results)))  # long before it's due
    rig.worker.wait_idle()

    assert saved_after == [2]         # both windows were transcribed before the save ran
    assert loads.loads == 1 and transcribe.loaded_model() is None
    assert rig.scheduler.deferrals == 0


def test_save_with_too_little_ram_saves_what_is_transcribed_and_keeps_batching(tmp_path, loads):
    rig = make(tmp_path, ram=GIB, max_deferrals=1)
    rig.scheduler.submit(speech(2))
    saved = []
    rig.scheduler.after_pending(lambda: saved.append(True))
    rig.worker.wait_idle()

    assert saved == [True] and rig.results == []
    assert rig.scheduler.queued_windows() == 1
    assert rig.scheduler.mode == "batching"   # an early batch for a save doesn't count as a miss


def test_stop_transcribes_everything_queued(tmp_path, loads):
    rig = make(tmp_path)
    rig.scheduler.submit(speech(2))
    rig.scheduler.submit(speech(1))
    assert rig.scheduler.finish(sleep=lambda s: None) == 0
    assert [r[0] for r in rig.results] == [2.0, 1.0]
    assert transcribe.loaded_model() is None and not rig.ledger.exists()


def test_stop_without_ram_waits_then_leaves_the_windows_for_resume(tmp_path, loads):
    rig = make(tmp_path, ram=GIB)
    rig.scheduler.submit(speech(2))
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        rig.clock.now += seconds

    assert rig.scheduler.finish(sleep=sleep, wait_seconds=12) == 1
    assert len(waits) == 3 and loads.loads == 0
    assert json.loads(rig.ledger.read_text(encoding="utf-8"))["windows"] == [{"offset_frames": 0, "frames": 2 * SR}]
    assert "--resume" in rig.scheduler.note


def test_stop_picks_up_ram_that_frees_while_it_waits(tmp_path, loads):
    rig = make(tmp_path, ram=GIB)
    rig.scheduler.submit(speech(2))

    def sleep(seconds):
        rig.ram["bytes"] = 8 * GIB

    assert rig.scheduler.finish(sleep=sleep) == 0
    assert [r[0] for r in rig.results] == [2.0]


# --- the recorder end to end ------------------------------------------------------------------

@pytest.fixture
def in_child(recorder, monkeypatch, tmp_path):
    """Battery batching in the recorder: windows go to (fake) worker processes, which log the
    windows they transcribe. Anything that would load the model or import torch in the
    recorder process itself is recorded instead, and must not happen."""
    calls = tmp_path / "worker_calls.txt"
    monkeypatch.setenv("FAKE_CHILD_CALLS", str(calls))
    in_process = []
    monkeypatch.setattr(transcribe, "get_model", lambda: in_process.append("get_model"))
    monkeypatch.setattr(transcribe, "start_dependency_preparation", lambda: in_process.append("torch import"))
    monkeypatch.setattr(transcribe, "start_model_preload", lambda: in_process.append("preload"))
    monkeypatch.setattr(main, "start_model_early_if_class_is_on", lambda: in_process.append("preload at menu"))
    monkeypatch.setattr(transcribe_worker, "available_ram", lambda: 8 * GIB)
    monkeypatch.setattr(batching, "available_ram", lambda: 8 * GIB)
    return SimpleNamespace(
        in_process=in_process,
        calls=lambda: [float(x) for x in calls.read_text(encoding="utf-8").split()] if calls.exists() else [])


def _run_recorder(recorder, monkeypatch, *extra):
    saves = []
    monkeypatch.setattr(main.notes, "format_and_save",
                        lambda code, title, text, date, **kw: (saves.append(text), (recorder.state / "n.md", "none"))[1])
    monkeypatch.setattr(sys, "argv", sys.argv + list(extra))
    main.run()
    wav = next(recorder.state.glob("TEST_1000_*.wav"))
    segments = [json.loads(line) for line in
                wav.with_name(wav.stem + "_segments.jsonl").read_text(encoding="utf-8").splitlines()]
    return saves, wav, segments


def test_stop_in_a_batching_recording_gives_the_same_transcript(recorder, monkeypatch, in_child):
    saves, wav, segments = _run_recorder(recorder, monkeypatch, "--battery-batching", "10")

    # Same windows, same order, same text and timings as the unbatched run in
    # test_shutdown_controls: nothing dropped or transcribed twice; only the timing moved.
    assert in_child.calls() == [1.0, 0.5]          # transcribed by a worker process
    assert recorder.model.calls == []              # never by a model in the recorder
    assert in_child.in_process == []               # which never loaded one or imported torch
    assert saves == ["window 1 window 2"]
    assert [(s["text"], s["start"], s["end"]) for s in segments] == [("window 1", 0.0, 1.0),
                                                                    ("window 2", 1.0, 1.5)]
    assert not wav.with_suffix(".queued.json").exists()
    assert not list(recorder.state.glob("*.failed.json"))
    assert transcribe.loaded_model() is None
    status = telemetry.read_status()
    assert status["battery_batching"]["mode"] == "batching"
    assert status["battery_batching"]["interval_minutes"] == 10
    assert status["battery_batching"]["queued_windows"] == 0
    assert status["transcription_tokens_generated"] == 20  # the first window's tokens count too
    assert status["model_device"] == "not checked (separate worker process per batch)"
    assert any("Battery batching on (command line)" in e["message"] for e in status["events"])
    assert not any(p.poll() is None for p in transcribe_worker._children)  # no worker left running


def test_the_saved_setting_turns_batching_on(recorder, monkeypatch, in_child):
    batching.save_minutes(5, main.LAST_CHOICES_PATH)
    saves, wav, segments = _run_recorder(recorder, monkeypatch)
    assert telemetry.read_status()["battery_batching"]["interval_minutes"] == 5
    assert saves == ["window 1 window 2"]
    assert in_child.calls() == [1.0, 0.5] and in_child.in_process == []


def test_batching_is_off_by_default(recorder, monkeypatch):
    saves, wav, segments = _run_recorder(recorder, monkeypatch)
    assert "battery_batching" not in telemetry.read_status()
    assert saves == ["window 1 window 2"]


def test_resume_transcribes_windows_a_crash_left_queued(tmp_path, monkeypatch, loads):
    """A recorder that crashed mid-interval leaves audio on disk that was never transcribed,
    and a ledger naming it. --resume re-transcribes the whole recording, those windows too."""
    state = tmp_path / "state"
    state.mkdir()
    stem = "TEST_1000_20261201_101500"
    wav = state / f"{stem}.wav"
    sf.write(str(wav), np.concatenate([speech(2), speech(2)]), SR, subtype="FLOAT")
    (state / f"{stem}_segments.jsonl").write_text(
        json.dumps({"text": "window 1", "start": 0.0, "end": 2.0}) + "\n", encoding="utf-8")
    (state / f"{stem}.queued.json").write_text(
        json.dumps({"windows": [{"offset_frames": 2 * SR, "frames": 2 * SR}]}), encoding="utf-8")
    monkeypatch.setattr(main, "STATE_DIR", state)
    saved = []
    monkeypatch.setattr(main.notes, "format_and_save",
                        lambda code, title, text, date, **kw: (saved.append(text), (tmp_path / "n.md", "none"))[1])
    monkeypatch.setattr(main.notes, "notes_path", lambda code: tmp_path / "n.md")

    main.run_resume(str(wav), SimpleNamespace(formatting="heuristic", chunk=2.0))

    assert loads.model.calls == [2.0, 2.0]
    assert saved == ["window 1 window 2"]
    lines = (state / f"{stem}_segments.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["start"] for line in lines] == [0.0, 2.0]
    assert not (state / f"{stem}.queued.json").exists()


def test_list_sessions_mentions_windows_never_transcribed(tmp_path, monkeypatch, capsys):
    state = tmp_path / "state"
    state.mkdir()
    stem = "TEST_1000_20261201_101500"
    sf.write(str(state / f"{stem}.wav"), speech(1), SR, subtype="FLOAT")
    (state / f"{stem}.queued.json").write_text(json.dumps({"windows": [{}, {}]}), encoding="utf-8")
    monkeypatch.setattr(main, "STATE_DIR", state)
    main.list_session_backups()
    assert "2 window(s) never transcribed" in capsys.readouterr().out


# --- the setting ------------------------------------------------------------------------------

def test_parse_minutes():
    assert [batching.parse_minutes(v) for v in ("off", "0", 0, "on", True, "5", 10, "60")] == [0, 0, 0, 10, 10, 5, 10, 60]
    assert [batching.parse_minutes(v) for v in ("61", "-1", "2.5", "soon", None, 0.5)] == [None] * 6


def test_command_line_beats_environment_beats_saved(tmp_path, monkeypatch):
    path = tmp_path / "choices.json"
    assert batching.resolve_minutes(None, path) == (0, "saved setting")   # off by default
    batching.save_minutes(5, path)
    assert batching.resolve_minutes(None, path) == (5, "saved setting")
    monkeypatch.setenv(batching.ENV_VAR, "15")
    assert batching.resolve_minutes(None, path) == (15, batching.ENV_VAR)
    monkeypatch.setenv(batching.ENV_VAR, "off")
    assert batching.resolve_minutes(None, path) == (0, batching.ENV_VAR)
    assert batching.resolve_minutes("2", path) == (2, "command line")
    with pytest.raises(ValueError):
        batching.resolve_minutes("90", path)


def test_the_setting_lives_beside_the_other_recorder_choices():
    main.save_last_choices(source="mic", formatting="auto")
    batching.save_minutes(5)
    main.save_last_choices(source="system")   # saving another answer keeps batching
    assert json.loads(main.LAST_CHOICES_PATH.read_text(encoding="utf-8")) == {
        "source": "system", "formatting": "auto", "battery_batch_minutes": 5}


def test_dashboard_setting_on_off_and_validation():
    assert batching.settings_status()["on"] is False
    on = batching.set_setting({"on": True, "minutes": 5})
    assert on["on"] is True and on["minutes"] == 5
    assert batching.saved_minutes() == 5
    off = batching.set_setting({"on": False})
    assert off["on"] is False and off["minutes"] == 5   # the interval is remembered for next time
    assert batching.saved_minutes() == 0
    for bad in ({"on": "yes"}, {"on": True, "minutes": 0}, {"on": True, "minutes": 61}, {"on": True, "minutes": True}):
        with pytest.raises(ValueError):
            batching.set_setting(bad)


def test_dashboard_routes_are_registered():
    import dashboard
    assert dashboard.FEATURE_GETS["/api/battery-batching"] == ("batching", "settings_status")
    assert dashboard.FEATURE_POSTS["/api/battery-batching"] == ("batching", "set_setting")


def test_diagnostics_page_shows_queue_and_next_batch():
    page = (Path(__file__).resolve().parents[1] / "dashboard" / "diagnostics.html").read_text(encoding="utf-8")
    assert "batchingMetric(active ? data.battery_batching : null)" in page
    assert "next batch" in page and "model kept loaded" in page and "/api/battery-batching" in page


def test_a_setting_changed_at_the_menu_applies_to_this_recording(recorder, monkeypatch, in_child):
    """Menu option 6 runs after launch; the recording that follows uses what it saved."""
    def change_then_record(args):
        batching.save_minutes(5, main.LAST_CHOICES_PATH)
        return "record"

    monkeypatch.setattr(main, "choose_action", change_then_record)
    cancels = []
    monkeypatch.setattr(transcribe, "cancel_model_preload", lambda: cancels.append(1))
    saves, wav, segments = _run_recorder(recorder, monkeypatch)
    assert telemetry.read_status()["battery_batching"]["interval_minutes"] == 5
    assert saves == ["window 1 window 2"]
    # Batching was still off when the menu appeared, so a class in session could have started
    # loading the model then; it is cancelled once batching turns out to be on.
    assert in_child.calls() == [1.0, 0.5] and in_child.in_process == ["preload at menu"]
    assert cancels == [1]
