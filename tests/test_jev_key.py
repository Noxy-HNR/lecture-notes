"""The TypeSafe key entered on the Diagnostics page: checked before saving, stored DPAPI-encrypted,
never sent back, and removable. No network: the check request is faked."""
import json

import pytest

import jev


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(jev, "SWITCHBOARD_ENV", tmp_path / "switchboard.env")
    monkeypatch.setattr(jev, "SETTINGS_PATH", tmp_path / "jev_settings.json")
    monkeypatch.setattr(jev, "KEY_PATH", tmp_path / "jev_key.dat")
    return tmp_path


KEY = "ts_live_0123456789abcdefABCDEF"


def accepting(monkeypatch, seen=None):
    def ask(state, questions, key=None, timeout=None):
        if seen is not None:
            seen.append(key)
        return {"answers": {"check": {"type": "noul", "noul": 0.9}}, "model": "jev", "input_tokens": 12}
    monkeypatch.setattr(jev, "ask", ask)


def failing(monkeypatch, kind, message):
    def ask(*a, **k):
        raise jev.JevError(kind, message)
    monkeypatch.setattr(jev, "ask", ask)


def test_an_accepted_key_is_saved_encrypted_and_used(monkeypatch):
    seen = []
    accepting(monkeypatch, seen)
    result = jev.save_key(f"  {KEY}\n")
    assert result == {"verified": True, "note": "TypeSafe accepted the key"}
    assert seen == [KEY], "the check used the pasted key, trimmed"
    assert KEY.encode() not in jev.KEY_PATH.read_bytes(), "never stored readable"
    assert jev.api_key() == (KEY, "this app")
    assert jev.status() == {"enabled": True, "key": "this app", "ready": True}


def test_a_rejected_key_is_not_saved(monkeypatch):
    failing(monkeypatch, "auth", "TypeSafe answered HTTP 401")
    with pytest.raises(ValueError, match="didn't accept this key.*wasn't saved"):
        jev.save_key(KEY)
    assert not jev.KEY_PATH.exists() and jev.status()["key"] == "missing"


def test_a_key_is_saved_when_typesafe_cannot_be_reached(monkeypatch):
    failing(monkeypatch, "network", "TypeSafe request failed: URLError")
    result = jev.save_key(KEY)
    assert result["verified"] is False and "couldn't be reached" in result["note"]
    assert jev.api_key() == (KEY, "this app")


@pytest.mark.parametrize("bad", ["", "short", "has a space in the middle of it", None, 12345])
def test_something_that_is_not_a_key_is_refused_without_a_request(monkeypatch, bad):
    monkeypatch.setattr(jev, "ask", lambda *a, **k: pytest.fail("no request for an obviously bad key"))
    with pytest.raises(ValueError):
        jev.save_key(bad)
    assert not jev.KEY_PATH.exists()


def test_the_environment_wins_then_the_app_then_the_old_switchboard_file(monkeypatch):
    accepting(monkeypatch)
    jev.SWITCHBOARD_ENV.write_text("TYPESAFE_API_KEY=ts_from_switchboard_file\n", encoding="utf-8")
    assert jev.api_key() == ("ts_from_switchboard_file", "Switchboard settings")
    jev.save_key(KEY)
    assert jev.api_key() == (KEY, "this app")
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_from_environment_value")
    assert jev.api_key() == ("ts_from_environment_value", "environment")


def test_removing_the_key(monkeypatch):
    accepting(monkeypatch)
    jev.save_key(KEY)
    jev.remove_key()
    assert jev.status()["key"] == "missing"
    jev.remove_key()   # removing again is harmless


def test_a_damaged_key_file_counts_as_no_key():
    jev.KEY_PATH.write_bytes(b"not a DPAPI blob")
    assert jev.api_key() == (None, "missing")


def test_the_status_never_contains_the_key(monkeypatch):
    accepting(monkeypatch)
    jev.save_key(KEY)
    assert KEY not in json.dumps(jev.status()) and KEY not in jev.label()
