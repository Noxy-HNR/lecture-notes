"""Capture gaps (BIOL 1440, 2026-12-03: 46 of them, mostly as the NVIDIA GPU woke from D3).

The capture has a 2 s device buffer, runs at audio priority, isn't held up by the WAV reads a
battery batch makes, and every gap is logged per lecture with its time. No real audio device."""
import json
import threading
import time
import warnings

import numpy as np
import pytest

import audio
import capture
import capture_gaps
import main


@pytest.fixture
def gap_log(tmp_path, monkeypatch):
    path = tmp_path / "capture_gaps.jsonl"
    monkeypatch.setattr(capture_gaps, "LOG_PATH", path)
    return path


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_recorder_asks_windows_for_a_two_second_buffer(monkeypatch):
    requests = []

    class Device:
        def recorder(self, **kwargs):
            requests.append(kwargs)
    monkeypatch.setattr(audio, "pick_microphone", lambda: Device())
    audio.get_recorder("mic")
    assert requests[0]["blocksize"] == 2 * audio.SAMPLE_RATE  # was 4096 frames (256 ms)


def test_the_capture_thread_records_when_each_gap_happened_and_its_priority(monkeypatch):
    thread = capture.CaptureThread("mic")
    thread.on_block = lambda block: None
    router = audio._SoundcardWarnings(warnings, RuntimeWarning)

    class Recorder:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def record(self, numframes):
            router.warn("data discontinuity in recording", RuntimeWarning)
            router.warn("data discontinuity in recording", RuntimeWarning)
            thread._stop_event.set()
            return np.ones((numframes, 1), dtype=np.float32)
    restored = []
    monkeypatch.setattr(audio, "get_recorder", lambda source: Recorder())
    monkeypatch.setattr(audio, "prioritize_capture_thread", lambda: ("task", "audio priority (MMCSS)"))
    monkeypatch.setattr(audio, "restore_capture_thread", restored.append)
    before = time.time()
    thread._run()
    assert thread.discontinuities == 2 and len(thread.gap_times) == 2
    assert all(before <= at <= time.time() for at in thread.gap_times)
    assert thread.priority == "audio priority (MMCSS)" and restored == ["task"]


def test_priority_is_best_effort_and_always_answers():
    seen = {}

    def run():
        task, seen["what"] = audio.prioritize_capture_thread()
        audio.restore_capture_thread(task)
    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert isinstance(seen["what"], str) and seen["what"]


def test_gap_times_are_handed_out_once_across_a_reconnect():
    clock = [0.0]
    made = []

    class FakeCapture:
        last_audio_at = None
        def __init__(self):
            self.gap_times, self.discontinuities = [], 0
        def start(self): pass
        def seconds_since_audio(self, now): return now - clock[1] if len(clock) > 1 else 0.0
        def abandon(self): return None

    def make():
        made.append(FakeCapture())
        return made[-1]
    watchdog = main.CaptureWatchdog(make, clock=lambda: clock[0])
    made[0].gap_times += [10.0, 11.0]
    assert watchdog.take_gap_times() == [10.0, 11.0]
    made[0].gap_times.append(12.0)
    assert watchdog.take_gap_times() == [12.0]
    made[0].gap_times.append(13.0)          # not yet handed out when the device freezes
    clock[:] = [40.0, 0.0]                  # 40 s without audio: reconnect
    watchdog.check()
    assert len(made) == 2
    made[1].gap_times.append(50.0)
    assert watchdog.take_gap_times() == [13.0, 50.0]
    assert watchdog.take_gap_times() == []


def test_each_gap_is_logged_with_where_it_is_in_the_recording(gap_log):
    start = time.mktime((2026, 12, 3, 12, 43, 3, 0, 0, -1))
    entries = capture_gaps.record_gaps("BIOL_1440_20261203_124303", [start + 1910.4], start)
    assert read_log(gap_log) == entries
    assert entries[0]["time"] == "13:14:53" and entries[0]["offset_seconds"] == 1910.4
    assert capture_gaps.describe(entries) == "at 13:14:53 (31:50 into the recording)"
    assert capture_gaps.record_gaps("X", [], start) == [] and len(read_log(gap_log)) == 1


def test_the_summary_compares_audio_with_the_time_it_covered(gap_log):
    capture_gaps.record_summary("A_20261201_121553", 0, 3000.0, 3000.2)
    entry = capture_gaps.record_summary("B_20261203_124303", 46, 2450.0, 2457.6)
    assert entry["drift_seconds"] == 7.6 and entry["gaps"] == 46
    found = capture_gaps.summaries()
    assert set(found) == {"A_20261201_121553", "B_20261203_124303"}
    assert found["B_20261203_124303"]["gaps"] == 46


def test_a_log_that_cannot_be_written_never_stops_the_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_gaps, "LOG_PATH", tmp_path / "missing" / "deeper" / "log.jsonl")
    capture_gaps.record_gaps("X", [time.time()], time.time())   # must not raise
    capture_gaps.record_summary("X", 1, 1.0, 1.0)
    garbage = tmp_path / "garbage.jsonl"
    garbage.write_text("not json\n[1,2]\n", encoding="utf-8")
    assert capture_gaps.summaries(garbage) == {}


def test_the_wav_is_not_flushed_on_every_block(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "WAV_FLUSH_SECONDS", 3600)
    session = main.Session(tmp_path / "TEST_20261203_120000.wav")
    flushes = []
    real = session._sf.flush
    monkeypatch.setattr(session._sf, "flush", lambda: flushes.append(1) or real())
    blocks = [np.full(8000, i / 10, dtype=np.float32) for i in range(6)]
    for block in blocks:
        session.persist_audio(block)
    assert flushes == []
    # A batch reading frames newer than the last flush flushes first and gets them exactly.
    np.testing.assert_array_equal(session.read_audio(8000 * 4, 8000 * 2), np.concatenate(blocks[4:]))
    assert flushes == [1]
    session.read_audio(0, 8000)
    assert flushes == [1]
    session.close()


def test_reading_a_window_does_not_hold_up_the_capture_thread(tmp_path, monkeypatch):
    session = main.Session(tmp_path / "TEST_20261203_120000.wav")
    session.persist_audio(np.zeros(16000, dtype=np.float32))
    reading, release = threading.Event(), threading.Event()
    real_read = session._read_wav

    def slow_read(offset, frames):
        reading.set()
        release.wait(5)
        return real_read(offset, frames)
    monkeypatch.setattr(session, "_read_wav", slow_read)
    reader = threading.Thread(target=session.read_audio, args=(0, 16000))
    reader.start()
    assert reading.wait(5)
    started = time.monotonic()
    session.persist_audio(np.ones(8000, dtype=np.float32))   # would wait for the read before
    assert time.monotonic() - started < 1
    release.set()
    reader.join(5)
    session.close()
