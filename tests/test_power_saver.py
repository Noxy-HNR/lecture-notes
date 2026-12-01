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


def test_set_mode_rejects_anything_but_a_boolean(plan):
    with pytest.raises(ValueError):
        power_saver.set_mode({"on": "yes"})
