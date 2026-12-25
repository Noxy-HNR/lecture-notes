"""MAX POWER SAVING: battery values are saved before they change and put back exactly, and
plugged-in (AC) values are never written. powercfg and the process sweep are faked."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import power_saver


class FakePowercfg:
    def __init__(self, dc):
        self.dc = dict(dc)          # setting GUID -> battery value
        self.calls = []

    def __call__(self, args):
        self.calls.append(args)
        if args[1] == "/query":
            setting = args[4]
            if setting not in self.dc:
                return 1, "The power scheme, subgroup or setting specified does not exist."
            return 0, f"    Current AC Power Setting Index: 0x00000000\n    Current DC Power Setting Index: 0x{self.dc[setting]:08x}\n"
        if args[1] == "/setdcvalueindex":
            self.dc[args[4]] = int(args[5])
            return 0, ""
        if args[1] == "/setactive":
            return 0, ""
        raise AssertionError(f"unexpected powercfg call: {args}")


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(power_saver, "STATE_PATH", tmp_path / "power_saver.json")
    monkeypatch.setattr(power_saver.sys, "platform", "win32")
    import power
    monkeypatch.setattr(power, "on_battery", lambda: True)
    before = {setting: 7 for _, _, setting, _, _ in power_saver.SETTINGS}
    before.pop(power_saver.SETTINGS[1][2])   # one setting this PC's plan doesn't have
    return FakePowercfg(before), before


def test_on_applies_battery_values_and_off_restores_them_exactly(plan):
    fake, before = plan
    on = power_saver.turn_on(run=fake, sweep=lambda: ["swept"])
    assert on["on"] is True
    for key, _, setting, target, _ in power_saver.SETTINGS:
        if setting in before:
            assert fake.dc[setting] == target
    assert "swept" in on["last_report"]
    assert any("not available" in line for line in on["last_report"])

    off = power_saver.turn_off(run=fake)
    assert off["on"] is False
    assert fake.dc == before


def test_never_writes_plugged_in_values(plan):
    fake, _ = plan
    power_saver.turn_on(run=fake, sweep=lambda: [])
    power_saver.turn_off(run=fake)
    assert not any(re.search(r"setacvalueindex|/change", " ".join(c), re.I) for c in fake.calls)


def test_turning_on_twice_keeps_the_original_saved_values(plan):
    fake, before = plan
    power_saver.turn_on(run=fake, sweep=lambda: [])
    again = power_saver.turn_on(run=fake, sweep=lambda: ["swept again"])
    assert "swept again" in again["last_report"]
    power_saver.turn_off(run=fake)
    assert fake.dc == before          # the second "on" did not save the MAX values as originals


def test_saved_values_reach_disk_before_anything_changes(plan, monkeypatch):
    fake, before = plan
    seen = {}

    def write(sub, setting, value, run):
        seen.setdefault("file", power_saver._load())
        return True
    monkeypatch.setattr(power_saver, "write_battery_value", write)
    power_saver.turn_on(run=fake, sweep=lambda: [])
    assert seen["file"]["on"] is True and seen["file"]["saved"]


def test_a_failed_restore_keeps_its_original_value_for_a_retry(plan, monkeypatch):
    fake, before = plan
    power_saver.turn_on(run=fake, sweep=lambda: [])
    stubborn = power_saver.SETTINGS[0][2]
    real_write = power_saver.write_battery_value
    refusals = {"left": 1}

    def write(sub, setting, value, run):
        if setting == stubborn and refusals["left"]:
            refusals["left"] -= 1
            return False
        return real_write(sub, setting, value, run)
    monkeypatch.setattr(power_saver, "write_battery_value", write)

    first = power_saver.turn_off(run=fake)
    assert first["on"] is True                      # still on: one setting is still changed
    assert power_saver._load()["saved"] == {power_saver.SETTINGS[0][0]: before[stubborn]}
    assert any("could not restore" in line for line in first["last_report"])

    second = power_saver.turn_off(run=fake)
    assert second["on"] is False
    assert fake.dc == before


def test_two_tabs_turning_it_on_at_once_keep_the_real_originals(plan, monkeypatch):
    """Forces the bad interleaving: tab B reads "off" before tab A saves "on", then snapshots
    after A has applied. Without the lock B saves A's power-saving values as the originals."""
    import threading
    fake, before = plan
    b_loaded, a_done = threading.Event(), threading.Event()
    real_load, real_read = power_saver._load, power_saver.read_battery_value

    def load():
        state = real_load()
        if threading.current_thread().name == "B":
            b_loaded.set()
        return state

    def read(sub, setting, run):
        if threading.current_thread().name == "A":
            b_loaded.wait(0.5)                       # let B load first (it can't, under the lock)
        else:
            a_done.wait(2)                           # B snapshots only after A has applied
        return real_read(sub, setting, run)
    monkeypatch.setattr(power_saver, "_load", load)
    monkeypatch.setattr(power_saver, "read_battery_value", read)

    def tab_a():
        power_saver.turn_on(run=fake, sweep=lambda: [])
        a_done.set()
    a = threading.Thread(target=tab_a, name="A")
    b = threading.Thread(target=power_saver.turn_on, kwargs={"run": fake, "sweep": lambda: []}, name="B")
    a.start(); b.start(); a.join(); b.join()
    monkeypatch.setattr(power_saver, "read_battery_value", real_read)
    power_saver.turn_off(run=fake)
    assert fake.dc == before


def test_set_mode_rejects_anything_but_a_boolean(plan):
    with pytest.raises(ValueError):
        power_saver.set_mode({"on": "yes"})


def test_page_polls_reuse_the_values_and_a_switch_reads_them_again(plan, monkeypatch):
    fake, _ = plan
    clock = [1000.0]
    monkeypatch.setattr(power_saver, "_run", fake)
    monkeypatch.setattr(power_saver, "_values", {"at": None, "rows": None})
    monkeypatch.setattr(power_saver.time, "monotonic", lambda: clock[0])
    queries = lambda: sum(call[1] == "/query" for call in fake.calls)
    settings = len(power_saver.SETTINGS)

    first = power_saver.status(run=fake)
    assert power_saver.status(run=fake) == first and queries() == settings
    clock[0] += power_saver.READ_AGAIN_SECONDS
    power_saver.status(run=fake)
    assert queries() == 2 * settings
    assert not any(row["applied"] for row in first["settings"])
    on = power_saver.turn_on(run=fake, sweep=lambda: [])
    assert [row["applied"] for row in on["settings"]].count(True) == settings - 1
    assert power_saver.status(run=fake)["settings"] == on["settings"]
