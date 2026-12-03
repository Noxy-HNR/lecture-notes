"""Closing the lid during a recording: the lid action waits until the notes are saved.

powercfg, sleep, hibernate and shut down are all faked here (and refused for every other test
in conftest.py). Nothing in this file changes the real lid-close setting or suspends the PC.
"""
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lid_override
import lid_watch
import main
import notes
import quick_save
import telemetry
from test_shutdown_controls import FakeCapture, _eventually, recorder  # noqa: F401  (fixture)

SCHEME = "381b4222-f694-41f0-9685-ff5bb260df2e"


class FakePowercfg:
    """A power plan with a lid-close action, driven through the same powercfg command lines."""

    def __init__(self, ac=1, dc=2, fail_writes=False):
        self.values = {"ac": ac, "dc": dc}
        self.fail_writes = fail_writes
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        verb = args[1]
        if verb == "/getactivescheme":
            return 0, f"Power Scheme GUID: {SCHEME}  (Balanced)\n"
        if verb == "/qh":
            return 0, (f"Power Scheme GUID: {SCHEME}  (Balanced)\n"
                       "      Possible Setting Index: 000\n"
                       f"    Current AC Power Setting Index: 0x{self.values['ac']:08x}\n"
                       f"    Current DC Power Setting Index: 0x{self.values['dc']:08x}\n")
        if verb in ("/setacvalueindex", "/setdcvalueindex"):
            if self.fail_writes:
                return 1, "Access denied"
            self.values["ac" if verb == "/setacvalueindex" else "dc"] = int(args[-1])
            return 0, ""
        if verb == "/setactive":
            return 0, ""
        raise AssertionError(f"unexpected powercfg call {args}")

    @property
    def lid(self):
        return self.values["ac"], self.values["dc"]


@pytest.fixture
def plan(monkeypatch, tmp_path):
    fake = FakePowercfg()
    monkeypatch.setattr(lid_override, "run", fake)
    monkeypatch.setattr(lid_override, "STATE_PATH", tmp_path / "lid_override.json")
    monkeypatch.setattr(lid_override, "_held", [])
    monkeypatch.setattr(lid_override, "_console_handler", object())  # never register a real one
    monkeypatch.setattr(lid_override.sys, "platform", "win32")
    return fake


def _saved(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TestOverride:
    def test_engage_saves_the_originals_first_then_sets_do_nothing(self, plan):
        hold = lid_override.LidOverride()
        assert hold.engage() and hold.engaged
        assert plan.lid == (0, 0)
        saved = _saved(lid_override.STATE_PATH)
        assert (saved["ac"], saved["dc"], saved["scheme"], saved["pid"]) == (1, 2, SCHEME, os.getpid())
        # The file was written before anything was changed.
        first_write = next(i for i, call in enumerate(plan.calls) if call[1].startswith("/set"))
        assert all(call[1] in ("/getactivescheme", "/qh") for call in plan.calls[:first_write])
        assert [SCHEME, lid_override.SUB_BUTTONS, lid_override.LIDACTION, "0"] == plan.calls[first_write][2:]

    def test_restore_puts_them_back_and_deletes_the_file(self, plan):
        hold = lid_override.LidOverride()
        hold.engage()
        assert hold.restore() and not hold.engaged
        assert plan.lid == (1, 2)
        assert not lid_override.STATE_PATH.exists()
        calls = len(plan.calls)
        assert hold.restore()  # a second restore (atexit after the finally block) does nothing
        assert len(plan.calls) == calls

    def test_a_half_restored_leftover_still_remembers_the_other_original(self, plan):
        plan.values.update(ac=1, dc=0)  # an earlier restore died after the plugged-in write
        lid_override.STATE_PATH.write_text(json.dumps({"scheme": SCHEME, "ac": 1, "dc": 2, "pid": 999999999}))
        hold = lid_override.LidOverride()
        assert hold.engage() and hold.original == (1, 2)
        hold.restore()
        assert plan.lid == (1, 2)

    def test_a_leftover_file_keeps_the_real_originals_instead_of_saving_do_nothing(self, plan):
        plan.values.update(ac=0, dc=0)  # what a crashed recorder left behind
        lid_override.STATE_PATH.write_text(json.dumps({"scheme": SCHEME, "ac": 1, "dc": 2, "pid": 999999999}))
        hold = lid_override.LidOverride()
        assert hold.engage()
        assert hold.original == (1, 2) and (_saved(lid_override.STATE_PATH)["ac"], _saved(lid_override.STATE_PATH)["dc"]) == (1, 2)
        hold.restore()
        assert plan.lid == (1, 2)

    def test_a_lid_that_already_does_nothing_is_left_alone(self, plan):
        plan.values.update(ac=0, dc=0)
        hold = lid_override.LidOverride()
        assert not hold.engage()
        assert not any(call[1].startswith("/set") for call in plan.calls)
        assert not lid_override.STATE_PATH.exists()

    def test_a_refused_change_is_undone_and_reported(self, plan):
        plan.fail_writes = True
        hold = lid_override.LidOverride()
        assert not hold.engage() and not hold.engaged
        assert "powercfg" in hold.problem and plan.lid == (1, 2)
        assert not lid_override.STATE_PATH.exists()

    def test_a_failed_restore_keeps_the_file_for_the_next_start(self, plan):
        hold = lid_override.LidOverride()
        hold.engage()
        plan.fail_writes = True
        assert not hold.restore() and hold.engaged
        assert lid_override.STATE_PATH.exists()
        plan.fail_writes = False
        assert lid_override.restore_after_crash() is not None  # this pid counts as gone: it's us
        assert plan.lid == (1, 2) and not lid_override.STATE_PATH.exists()

    def test_closing_the_console_window_restores_but_ctrl_c_does_not(self, plan):
        hold = lid_override.LidOverride()
        hold.engage()
        assert lid_override.on_console_event(0) is False  # CTRL_C: the recorder's own handler runs
        assert plan.lid == (0, 0) and hold.engaged
        assert lid_override.on_console_event(lid_override.CTRL_CLOSE_EVENT) is False
        assert plan.lid == (1, 2) and not hold.engaged


class TestCrashRestore:
    def _leave(self, plan, pid=999999999, started=None):
        plan.values.update(ac=0, dc=0)
        lid_override.STATE_PATH.write_text(json.dumps(
            {"scheme": SCHEME, "ac": 3, "dc": 2, "pid": pid, "process_started": started}))

    def test_a_crashed_recorder_s_override_is_put_back_at_startup(self, plan):
        self._leave(plan)
        message = lid_override.restore_after_crash()
        assert "shut down" in message and "hibernate" in message
        assert plan.lid == (3, 2) and not lid_override.STATE_PATH.exists()

    def test_a_recorder_that_is_still_running_keeps_its_override(self, plan, monkeypatch):
        self._leave(plan, pid=4242, started=1000.0)
        monkeypatch.setattr(lid_override, "_process_started", lambda pid: 1000.5 if pid == 4242 else None)
        assert lid_override.restore_after_crash() is None
        assert plan.lid == (0, 0) and lid_override.STATE_PATH.exists()

    def test_a_reused_pid_is_not_mistaken_for_the_recorder(self, plan, monkeypatch):
        self._leave(plan, pid=4242, started=1000.0)
        monkeypatch.setattr(lid_override, "_process_started", lambda pid: 5000.0)
        lid_override.restore_after_crash()
        assert plan.lid == (3, 2)

    def test_a_setting_the_user_changed_since_is_kept(self, plan):
        self._leave(plan)
        plan.values.update(ac=1, dc=1)
        assert lid_override.restore_after_crash() is None
        assert plan.lid == (1, 1) and not lid_override.STATE_PATH.exists()

    def test_a_partial_restore_is_finished_not_forgotten(self, plan):
        self._leave(plan)
        plan.values.update(ac=3)  # the plugged-in value went back; the battery write failed
        assert "hibernate" in lid_override.restore_after_crash()
        assert plan.lid == (3, 2) and not lid_override.STATE_PATH.exists()

    def test_a_user_change_on_one_source_is_kept_and_the_other_restored(self, plan):
        self._leave(plan)
        plan.values.update(dc=1)  # the user picked Sleep on battery since
        lid_override.restore_after_crash()
        assert plan.lid == (3, 1)

    def test_an_unreadable_file_is_removed_with_a_warning(self, plan):
        lid_override.STATE_PATH.write_text("{not json")
        assert "unreadable" in lid_override.restore_after_crash()
        assert not lid_override.STATE_PATH.exists()

    def test_the_recorder_and_the_dashboard_both_restore_at_startup(self, plan, monkeypatch, capsys):
        self._leave(plan)
        monkeypatch.setattr(sys, "argv", ["main.py", "--list"])
        main.run()
        assert plan.lid == (3, 2) and "Restored your lid-close setting" in capsys.readouterr().out

        self._leave(plan)
        import dashboard

        class Server:
            def __init__(self, *a):
                pass

            def serve_forever(self):
                pass

            def server_close(self):
                pass
        monkeypatch.setattr(dashboard, "ThreadingHTTPServer", Server)
        monkeypatch.setattr(dashboard, "start_scanner", lambda: None)
        dashboard.serve(open_browser=False)
        assert plan.lid == (3, 2) and not lid_override.STATE_PATH.exists()


class TestTheLidAction:
    @pytest.fixture
    def power(self, monkeypatch):
        calls = []
        monkeypatch.setattr(lid_override, "suspend", lambda hibernate: calls.append(("suspend", hibernate)) or True)
        monkeypatch.setattr(lid_override, "shut_down", lambda: calls.append(("shut down",)) or True)
        monkeypatch.setattr(lid_override, "hibernate_available", lambda: True)
        return calls

    def test_each_action(self, power, monkeypatch):
        assert lid_override.carry_out(lid_override.DO_NOTHING) == "nothing" and power == []
        assert lid_override.carry_out(lid_override.SLEEP) == "sleeping"
        assert lid_override.carry_out(lid_override.HIBERNATE) == "hibernating"
        assert lid_override.carry_out(lid_override.SHUT_DOWN) == "shutting down"
        assert power == [("suspend", False), ("suspend", True), ("shut down",)]

    def test_hibernate_falls_back_to_sleep_when_it_is_off(self, power, monkeypatch):
        monkeypatch.setattr(lid_override, "hibernate_available", lambda: False)
        assert "unavailable" in lid_override.carry_out(lid_override.HIBERNATE)
        assert power == [("suspend", False)]

    def test_settle_uses_the_action_for_the_current_power_source(self, plan):
        for battery, expected in ((True, 2), (False, 1)):
            hold = lid_override.LidOverride()
            hold.engage()
            assert lid_override.settle(hold, True, True, lambda: battery) == expected
            assert plan.lid == (1, 2)

    def test_a_reopened_lid_just_gets_its_settings_back(self, plan):
        hold = lid_override.LidOverride()
        hold.engage()
        assert lid_override.settle(hold, lid_closed_now=False, closed_while_held=True,
                                   on_battery=lambda: True) == lid_override.DO_NOTHING
        assert plan.lid == (1, 2)

    def test_no_action_unless_the_lid_closed_while_held(self, plan):
        hold = lid_override.LidOverride()
        hold.engage()
        # Recording started with the lid already shut (docked): stopping must not sleep it.
        assert lid_override.settle(hold, True, False, lambda: True) == lid_override.DO_NOTHING
        assert lid_override.settle(None, True, True, lambda: True) == lid_override.DO_NOTHING


class TestDrafts:
    def test_draft_goes_inside_the_session_and_comes_back_out(self, tmp_path):
        path = tmp_path / "notes.md"
        path.write_text("# Bio (BIOL 1440)\n\n<!-- session:S1 -->\n## Day\n- autosaved\n<!-- /session:S1 -->\n",
                        encoding="utf-8")
        assert quick_save.write_draft(path, "BIOL 1440", "Bio", "S1", "Day", "the cell membrane",
                                      resume_hint='python src/main.py --resume "x.wav"')
        text = path.read_text(encoding="utf-8")
        assert text.index("autosaved") < text.index("the cell membrane") < text.index("<!-- /session:S1 -->")
        assert "--resume" in text and quick_save.has_draft(path, "S1")
        assert "the cell membrane" not in quick_save.without_drafts(text)
        assert quick_save.remove_draft(path, "S1")
        assert path.read_text(encoding="utf-8").replace("\n\n", "\n") == \
            "# Bio (BIOL 1440)\n<!-- session:S1 -->\n## Day\n- autosaved\n<!-- /session:S1 -->\n"

    def test_the_formatter_is_not_shown_the_draft_as_previous_notes(self, tmp_path, monkeypatch):
        path = tmp_path / "notes.md"
        monkeypatch.setattr(notes, "notes_path", lambda code: path)
        quick_save.write_draft(path, "BIOL 1440", "Bio", "S1", "Day", "UNFORMATTED TAIL TEXT")
        prompts = []
        monkeypatch.setattr(notes, "_proofread", lambda title, code, text: text)
        monkeypatch.setattr(notes, "_try_claude_cli_format",
                            lambda prompt, timeout=None: prompts.append(prompt) or "## Day\n- formatted")
        notes.format_and_save("BIOL 1440", "Bio", "UNFORMATTED TAIL TEXT", "Day", session_id="S1")
        assert prompts[0].count("UNFORMATTED TAIL TEXT") == 1  # only as the transcript itself


class TestUnfinishedSessions:
    def test_a_session_without_its_final_save_is_announced_with_the_resume_command(self, tmp_path, monkeypatch, capsys):
        wav = tmp_path / "BIOL_1440_20261203_121500.wav"
        wav.write_bytes(b"RIFF")
        quick_save.mark_final_save_pending(wav)
        data = json.loads(quick_save.marker_path(wav).read_text())
        data["pid"] = 999999999  # that recorder is gone
        quick_save.marker_path(wav).write_text(json.dumps(data))
        monkeypatch.setattr(main, "STATE_DIR", tmp_path)
        main.announce_unfinished_sessions()
        out = capsys.readouterr().out
        assert f'python src/main.py --resume "{wav}"' in out

    def test_running_and_pruned_sessions_are_not_announced(self, tmp_path):
        live = tmp_path / "A_20261203_121500.wav"
        live.write_bytes(b"RIFF")
        quick_save.mark_final_save_pending(live)
        data = json.loads(quick_save.marker_path(live).read_text())
        data["pid"] = os.getppid()  # a recorder that is still running (stands in: our parent)
        import psutil
        data["process_started"] = psutil.Process(os.getppid()).create_time()
        quick_save.marker_path(live).write_text(json.dumps(data))
        pruned = tmp_path / "B_20261203_121500.wav"
        quick_save.marker_path(pruned).write_text("{}")
        assert quick_save.unfinished_sessions(tmp_path) == []
        assert not quick_save.marker_path(pruned).exists()


# --- the whole recorder: lid closed during a recording -------------------------------------------

class FakeLidWatcher(lid_watch.LidWatcher):
    """The real watcher's handle() logic, without Windows: tests report the lid themselves."""
    made = []

    def start(self, timeout=3.0):
        FakeLidWatcher.made.append(self)
        self.available = True
        self.handle(lid_watch.LID_OPEN)  # Windows' first report: where the lid is now
        return True

    def stop(self):
        pass


class LidCapture(FakeCapture):
    """Two blocks of speech, then the lid closes while the third collection is filling."""

    def collect_chunk(self, target_seconds, interrupt_event=None, **kwargs):
        self.collections += 1
        if self.collections <= 2:
            return self._speech(0.5)
        partial = self._speech(0.3)
        FakeLidWatcher.made[0].handle(lid_watch.LID_CLOSED)
        assert _eventually(interrupt_event.is_set), "a lid close must wake the collection"
        return partial


@pytest.fixture
def lid_recorder(recorder, plan, monkeypatch, tmp_path):
    FakeLidWatcher.made = []
    monkeypatch.setattr(main.lid_watch, "LidWatcher", FakeLidWatcher)
    monkeypatch.setattr(main.capture_module, "CaptureThread",
                        lambda source, on_block=None: LidCapture(source, on_block))
    events = []
    monkeypatch.setattr(main.keep_awake, "allow_sleep", lambda: events.append("allow sleep"))
    monkeypatch.setattr(lid_override, "suspend", lambda hibernate: events.append(("suspend", hibernate)) or True)
    monkeypatch.setattr(lid_override, "hibernate_available", lambda: True)
    import power
    monkeypatch.setattr(power, "on_battery", lambda: True)
    recorder.events = events
    recorder.plan = plan
    recorder.notes = tmp_path / "notes.md"
    return recorder


def _wav(recorder):
    return next(recorder.state.glob("TEST_1000_*.wav"))


def test_lid_close_stops_saves_while_held_then_hibernates(lid_recorder, monkeypatch):
    seen = {}

    def final_save(code, title, text, date, mode=None, session_id=None, **kwargs):
        # The formatted save runs with the lid still held, the laptop still kept awake, and the
        # unformatted draft already in the notes.
        seen.update(lid=lid_recorder.plan.lid, events=list(lid_recorder.events), text=text,
                    draft=quick_save.has_draft(lid_recorder.notes, session_id),
                    marker=quick_save.marker_path(_wav(lid_recorder)).exists())
        return lid_recorder.notes, "none"

    monkeypatch.setattr(main.notes, "format_and_save", final_save)
    main.run()

    assert seen == {"lid": (0, 0), "events": [], "text": "window 1 window 2", "draft": True, "marker": True}
    assert lid_recorder.plan.lid == (1, 2)                         # the user's setting is back
    assert lid_recorder.events == ["allow sleep", ("suspend", True)]  # on battery: hibernate, last
    assert not quick_save.has_draft(lid_recorder.notes, _wav(lid_recorder).stem)
    assert not quick_save.marker_path(_wav(lid_recorder)).exists()
    assert not lid_override.STATE_PATH.exists()
    messages = [e["message"] for e in telemetry.read_status()["events"]]
    assert any("Laptop lid closed - stopping" in m for m in messages)


def test_lid_reopened_before_the_save_finishes_just_restores(lid_recorder, monkeypatch):
    def final_save(code, title, text, date, mode=None, session_id=None, **kwargs):
        FakeLidWatcher.made[0].handle(lid_watch.LID_OPEN)
        return lid_recorder.notes, "none"

    monkeypatch.setattr(main.notes, "format_and_save", final_save)
    main.run()
    assert lid_recorder.plan.lid == (1, 2)
    assert lid_recorder.events == ["allow sleep"]  # no sleep or hibernate


def test_plugged_in_lid_close_sleeps_after_the_save(lid_recorder, monkeypatch):
    import power
    monkeypatch.setattr(power, "on_battery", lambda: False)
    monkeypatch.setattr(main.notes, "format_and_save", lambda *a, **k: (lid_recorder.notes, "none"))
    main.run()
    assert lid_recorder.events == ["allow sleep", ("suspend", False)]


def test_lid_closed_during_a_save_started_by_ctrl_c_still_sleeps_afterwards(lid_recorder, monkeypatch):
    monkeypatch.setattr(main.capture_module, "CaptureThread",
                        lambda source, on_block=None: FakeCapture(source, on_block))  # stops with Ctrl+C

    def final_save(code, title, text, date, mode=None, session_id=None, **kwargs):
        FakeLidWatcher.made[0].handle(lid_watch.LID_CLOSED)  # closed while the notes are saving
        assert lid_recorder.plan.lid == (0, 0)
        return lid_recorder.notes, "none"

    monkeypatch.setattr(main.notes, "format_and_save", final_save)
    main.run()
    assert lid_recorder.events == ["allow sleep", ("suspend", True)]
    assert lid_recorder.plan.lid == (1, 2)


def test_ctrl_c_with_the_lid_open_changes_nothing_but_the_hold(lid_recorder, monkeypatch):
    monkeypatch.setattr(main.capture_module, "CaptureThread",
                        lambda source, on_block=None: FakeCapture(source, on_block))
    monkeypatch.setattr(main.notes, "format_and_save", lambda *a, **k: (lid_recorder.notes, "none"))
    main.run()
    assert lid_recorder.events == ["allow sleep"]
    assert lid_recorder.plan.lid == (1, 2)
    assert not quick_save.marker_path(_wav(lid_recorder)).exists()


def test_a_failed_final_save_keeps_the_draft_and_the_marker_but_still_restores(lid_recorder, monkeypatch, capsys):
    monkeypatch.setattr(main, "FINAL_SAVE_RETRY_SECONDS", 0)

    def failing(*a, **k):
        raise OSError("notes file locked")

    monkeypatch.setattr(main.notes, "format_and_save", failing)
    main.run()
    wav = _wav(lid_recorder)
    assert quick_save.has_draft(lid_recorder.notes, wav.stem)
    assert "window 1 window 2" in lid_recorder.notes.read_text(encoding="utf-8")
    assert quick_save.marker_path(wav).exists()
    assert lid_recorder.plan.lid == (1, 2)
    assert lid_recorder.events == ["allow sleep", ("suspend", True)]


def test_lid_close_without_the_hold_still_writes_the_draft_and_never_sleeps(lid_recorder, monkeypatch):
    lid_recorder.plan.fail_writes = True  # powercfg refused: Windows keeps the lid action
    seen = {}

    def final_save(code, title, text, date, mode=None, session_id=None, **kwargs):
        seen["draft"] = quick_save.has_draft(lid_recorder.notes, session_id)
        return lid_recorder.notes, "none"

    monkeypatch.setattr(main.notes, "format_and_save", final_save)
    main.run()
    assert seen == {"draft": True}
    assert lid_recorder.events == ["allow sleep"]  # Windows handled that lid close itself
    assert lid_recorder.plan.lid == (1, 2)


def test_a_refused_sleep_is_reported_as_still_on(monkeypatch):
    monkeypatch.setattr(lid_override, "suspend", lambda hibernate: "display")
    assert "still on" in lid_override.carry_out(lid_override.SLEEP)


def test_a_leftover_file_does_not_override_a_setting_changed_since(plan):
    lid_override.STATE_PATH.write_text(json.dumps({"scheme": SCHEME, "ac": 3, "dc": 3, "pid": 999999999}))
    plan.values.update(ac=1, dc=1)  # the user picked Sleep after the crash
    hold = lid_override.LidOverride()
    assert hold.engage() and hold.original == (1, 1)
    hold.restore()
    assert plan.lid == (1, 1)
