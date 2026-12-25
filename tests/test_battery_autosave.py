"""A mid-lecture save proofreads and formats in one Claude call instead of two (each Claude CLI
launch costs ~0.3-0.7 GB and a burst of CPU), on battery or plugged in. The final save keeps the
normal two-step path."""
import pytest

import main
import power


class FakeSession:
    session_id = "TEST_1000_20261203_090000"
    best_save_method = None

    def take_pending(self, run_diarization=False):
        return "the cell membrane is a lipid bilayer", None

    def note_saved(self, method):
        pass


@pytest.mark.parametrize("on_battery, is_final, combined", [
    (True, False, True),     # battery autosave: one call
    (True, True, False),     # final save: unchanged
    (False, False, True),    # plugged in: the same one call
    (False, True, False),    # plugged-in final save: unchanged
])
def test_autosave_uses_one_claude_call(monkeypatch, tmp_path, on_battery, is_final, combined):
    calls = []

    def fake_save(code, title, text, date, mode="auto", combine_proofread=False, session_id=None, **kwargs):
        calls.append(combine_proofread)
        return tmp_path / "notes.md", "cli"

    monkeypatch.setattr(power, "on_battery", lambda: on_battery)
    monkeypatch.setattr(main.notes, "format_and_save", fake_save)
    cls = {"code": "TEST 1000", "title": "Test"}
    assert main._save(cls, FakeSession(), "Thursday, December 3, 2026", "auto", is_final=is_final) is True
    assert calls == [combined]
