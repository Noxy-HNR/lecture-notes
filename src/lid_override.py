"""Holds the laptop's lid-close action while a lecture is recording, then honors it.

Windows never lets an app veto a lid action. On 2026-12-03 the lid watch caught a lid close
and began saving, but the lid action shut the laptop down 20 seconds later, before the final
save. So while a recording runs, the recorder takes over the lid action itself:

1. `LidOverride.engage()` saves the user's lid-close actions (plugged in and on battery) to
   state/lid_override.json, then sets both to "Do nothing" on the active power plan.
2. Closing the lid stops the recording as before (lid_watch.py). The laptop stays awake, held
   by keep_awake.py, until the notes are saved.
3. `settle()` puts the user's values back and returns what the lid should do now. That is the
   user's own action for the current power source when the lid was closed while held and is
   still closed, and nothing otherwise. `carry_out()` then sleeps, hibernates or shuts down.

The saved values are put back on every exit path: the recorder's finally block, atexit, a
console-window close (SetConsoleCtrlHandler), and, after a hard kill or power loss,
`restore_after_crash()` at the next recorder or dashboard start. That function leaves the
file alone while the recorder that wrote it is still running, and only writes the saved
values back if the plan still holds this module's "Do nothing".

Lid close action indexes (powercfg SUB_BUTTONS LIDACTION): 0 nothing, 1 sleep, 2 hibernate,
3 shut down. The setting is hidden on this laptop, so reads use `powercfg /qh`; plain
`/query` prints nothing for it. Changing it needs no admin rights (checked on 2026-12-03).
"""
import atexit
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from storage import atomic_write

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "state" / "lid_override.json"

SUB_BUTTONS = "4f971e89-eebd-4455-a8de-9e59040e7347"
LIDACTION = "5ca83367-6e45-459f-a27b-476b1d01c936"
DO_NOTHING, SLEEP, HIBERNATE, SHUT_DOWN = 0, 1, 2, 3
ACTION_NAMES = {DO_NOTHING: "do nothing", SLEEP: "sleep", HIBERNATE: "hibernate", SHUT_DOWN: "shut down"}


def _run(args):
    """Runs a command without a console window; returns (exit code, output)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=20, creationflags=flags)
    except (OSError, subprocess.SubprocessError) as error:
        return 1, str(error)
    return done.returncode, (done.stdout or "") + (done.stderr or "")


# Tests replace these three (conftest.py) so no test can touch the real power plan or sleep.
run = _run


def _suspend(hibernate: bool):
    """True if Windows took the request; "display" if only the display-off fallback ran."""
    return _set_suspend_state(hibernate)


def _shut_down() -> bool:
    code, _ = run(["shutdown", "/s", "/t", "0"])
    return code == 0


suspend = _suspend
shut_down = _shut_down


# --- reading and writing the lid action ------------------------------------------------------

def active_scheme():
    """The active power plan's GUID, or "SCHEME_CURRENT" if it can't be read."""
    code, out = run(["powercfg", "/getactivescheme"])
    match = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", out)
    return match.group(1).lower() if code == 0 and match else "SCHEME_CURRENT"


def read_lid_actions(scheme="SCHEME_CURRENT"):
    """(plugged-in action, battery action), or None if they can't be read. The two "Current ...
    Index: 0x..." lines are the only hex values in the output, in that order, in any language."""
    code, out = run(["powercfg", "/qh", scheme, SUB_BUTTONS, LIDACTION])
    values = re.findall(r":\s*0x([0-9a-fA-F]+)\s*$", out, re.M)
    if code != 0 or len(values) < 2:
        return None
    return int(values[-2], 16), int(values[-1], 16)


def write_lid_actions(scheme, ac, dc) -> bool:
    ok = run(["powercfg", "/setacvalueindex", scheme, SUB_BUTTONS, LIDACTION, str(int(ac))])[0] == 0
    ok = run(["powercfg", "/setdcvalueindex", scheme, SUB_BUTTONS, LIDACTION, str(int(dc))])[0] == 0 and ok
    ok = run(["powercfg", "/setactive", "SCHEME_CURRENT"])[0] == 0 and ok  # applies the new values now
    return ok


# --- the saved originals ---------------------------------------------------------------------

def _process_started(pid):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def _owner_alive(saved) -> bool:
    """Whether the process that engaged the override is still running (not a reused pid)."""
    pid, started = saved.get("pid"), saved.get("process_started")
    if not isinstance(pid, int) or pid == os.getpid():
        return False
    now_started = _process_started(pid)
    if now_started is None:
        return False
    return started is None or abs(now_started - started) < 2.0


def _read_saved(path):
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or not all(isinstance(saved.get(k), int) for k in ("ac", "dc")):
        return None
    return saved


def merge_saved(current, saved):
    """The (plugged-in, battery) pair to restore: the saved value wherever the plan still holds
    this module's "Do nothing", and the current value wherever it holds anything else."""
    return tuple(was if now == DO_NOTHING else now for now, was in zip(current, saved))


def restore_after_crash(state_path=None):
    """Puts back lid actions a previous recorder left at "Do nothing" (a crash, a hard kill or
    a power loss), and deletes the saved file. Returns a message for the user, or None.

    Leaves everything alone while the recorder that wrote the file is still running. Each power
    source is handled on its own: one still at "Do nothing" gets its saved value back, and one
    holding anything else keeps it. That is either the user's newer choice or a value an earlier
    restore already put back before failing on the other source (a crash between the two
    writes, say), so a partial restore is finished instead of losing the saved value."""
    path = Path(state_path or STATE_PATH)
    if not path.exists():
        return None
    saved = _read_saved(path)
    if saved is None:
        path.unlink(missing_ok=True)
        return ("A saved lid-close setting in state/ was unreadable and was removed. Check "
                "Control Panel > Power Options > Choose what closing the lid does.")
    if _owner_alive(saved):
        return None
    scheme = saved.get("scheme") or "SCHEME_CURRENT"
    current = read_lid_actions(scheme)
    if current is None:
        return None  # can't tell what's set now; try again next start
    wanted = merge_saved(current, (saved["ac"], saved["dc"]))
    if wanted == current:
        path.unlink(missing_ok=True)
        return None
    if not write_lid_actions(scheme, *wanted):
        return None  # keep the file; the next start tries again
    path.unlink(missing_ok=True)
    return (f"Restored your lid-close setting (plugged in: {ACTION_NAMES.get(wanted[0], wanted[0])}, "
            f"on battery: {ACTION_NAMES.get(wanted[1], wanted[1])}). The last recording ended "
            "without putting it back.")


class LidOverride:
    """One recording's hold on the lid action. `engage()` and `restore()` never raise."""

    def __init__(self, state_path=None):
        self.state_path = Path(state_path or STATE_PATH)
        self.engaged = False
        self.original = None          # (plugged-in action, battery action) once known
        self.scheme = "SCHEME_CURRENT"
        self.problem = None           # why engage() or restore() failed, in plain words
        self._lock = threading.Lock()

    def engage(self) -> bool:
        """Saves the user's lid actions, then sets both to "Do nothing". True if it's held."""
        if sys.platform != "win32":
            return False
        try:
            return self._engage()
        except Exception as error:
            self.problem = f"{type(error).__name__}: {error}"
            return False

    def _engage(self) -> bool:
        with self._lock:
            # A file left by an earlier run holds the user's real values; what's set now may be
            # that run's "Do nothing". Never save 0/0 over them.
            leftover = _read_saved(self.state_path)
            if leftover is not None and _owner_alive(leftover):
                self.problem = "another recorder is already holding the lid action"
                return False
            scheme = leftover.get("scheme") if leftover else active_scheme()
            current = read_lid_actions(scheme)
            if current is None:
                self.problem = "couldn't read the lid-close setting (powercfg failed)"
                return False
            # Per power source, as in restore_after_crash: "Do nothing" now means the saved value.
            original = merge_saved(current, (leftover["ac"], leftover["dc"])) if leftover else current
            self.scheme, self.original = scheme, original
            if original == (DO_NOTHING, DO_NOTHING):
                self.state_path.unlink(missing_ok=True)
                return False  # closing the lid already does nothing; there's nothing to hold
            atomic_write(self.state_path, json.dumps({
                "scheme": scheme, "ac": original[0], "dc": original[1], "pid": os.getpid(),
                "process_started": _process_started(os.getpid()), "engaged_at": time.time(),
            }, indent=2), backup=False)
            if not write_lid_actions(scheme, DO_NOTHING, DO_NOTHING):
                write_lid_actions(scheme, *original)
                self.problem = "powercfg refused to change the lid-close setting"
                if read_lid_actions(scheme) == original:
                    self.state_path.unlink(missing_ok=True)
                return False
            self.engaged = True
            _hold(self)
            return True

    def restore(self) -> bool:
        """Puts the user's lid actions back and deletes the saved file. Safe to call repeatedly."""
        with self._lock:
            if not self.engaged:
                return True
            try:
                ok = write_lid_actions(self.scheme, *self.original)
            except Exception as error:
                ok, self.problem = False, f"{type(error).__name__}: {error}"
            if not ok:
                self.problem = self.problem or "powercfg failed to put the lid-close setting back"
                return False  # the file stays, so the next start puts them back
            self.engaged = False
            self.state_path.unlink(missing_ok=True)
            _release(self)
            return True

    def action_for(self, on_battery: bool) -> int:
        if not self.original:
            return DO_NOTHING
        return self.original[1] if on_battery else self.original[0]


def settle(override, lid_closed_now: bool, closed_while_held: bool, on_battery) -> int:
    """Ends the hold: restores the user's lid actions and returns the action the lid should take
    now. That is the user's own action for the current power source, but only if the lid was
    closed while it was held (Windows didn't act on that close) and is still closed. A lid
    opened again before the save finished gets nothing; the settings are just restored."""
    if override is None:
        return DO_NOTHING
    held = override.engaged
    override.restore()
    if not (held and closed_while_held and lid_closed_now):
        return DO_NOTHING
    try:
        battery = bool(on_battery())
    except Exception:
        battery = False
    return override.action_for(battery)


def carry_out(action: int) -> str:
    """Does what closing the lid would have done. Returns what happened, in plain words."""
    def sleep(label):
        result = suspend(False)
        if result == "display":
            return "sleep refused; turned the display off, but the laptop may be still on"
        return label if result else "sleep failed"

    if action == SLEEP:
        return sleep("sleeping")
    if action == HIBERNATE:
        if hibernate_available() and suspend(True):
            return "hibernating"
        return sleep("sleeping (hibernate unavailable)")
    if action == SHUT_DOWN:
        return "shutting down" if shut_down() else "shut down failed"
    return "nothing"


# --- Windows calls ---------------------------------------------------------------------------

def hibernate_available() -> bool:
    """Whether hibernation is on (powercfg /hibernate on) and supported, like `powercfg /a`."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.powrprof.IsPwrHibernateAllowed())
    except Exception:
        return False


def _enable_shutdown_privilege() -> bool:
    """SeShutdownPrivilege is present but disabled in a normal user's token; sleeping needs it on."""
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Luid", LUID), ("Attributes", wintypes.DWORD)]

    advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(LUID)]
    advapi32.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL, ctypes.POINTER(TOKEN_PRIVILEGES),
                                               wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(token)):
        return False
    try:
        privileges = TOKEN_PRIVILEGES(PrivilegeCount=1, Attributes=0x00000002)  # SE_PRIVILEGE_ENABLED
        if not advapi32.LookupPrivilegeValueW(None, "SeShutdownPrivilege", ctypes.byref(privileges.Luid)):
            return False
        ctypes.set_last_error(0)
        advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(privileges), 0, None, None)
        return kernel32.GetLastError() == 0
    finally:
        kernel32.CloseHandle(token)


def _set_suspend_state(hibernate: bool) -> bool:
    """SetSuspendState: hibernate (S4), or sleep. This laptop only has Modern Standby (S0 low
    power idle), where Microsoft doesn't say what a plain sleep request does, so if it's refused
    the display is switched off instead, which is how Modern Standby normally begins."""
    if sys.platform != "win32":
        return False
    try:
        _enable_shutdown_privilege()
        powrprof = ctypes.windll.powrprof
        powrprof.SetSuspendState.argtypes = [ctypes.c_ubyte, ctypes.c_ubyte, ctypes.c_ubyte]
        if powrprof.SetSuspendState(1 if hibernate else 0, 0, 0):
            return True
        if hibernate:
            return False
        # SC_MONITORPOWER, 2 = off, broadcast so the shell handles it.
        ctypes.windll.user32.PostMessageW(0xFFFF, 0x0112, 0xF170, 2)
        return "display"
    except Exception:
        return False


# --- exit paths ------------------------------------------------------------------------------

_held = []                 # overrides engaged in this process
_console_handler = None    # kept referenced so the ctypes callback isn't garbage collected
CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 2, 5, 6


def restore_all():
    for override in list(_held):
        override.restore()


def on_console_event(event) -> bool:
    """Closing the recorder's window ends the process without atexit, so put the lid action
    back first. Returns False always, so Ctrl+C still reaches the recorder's own handler."""
    if event in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT):
        restore_all()
    return False


def _hold(override):
    global _console_handler
    if override not in _held:
        _held.append(override)
    if len(_held) == 1 and not getattr(_hold, "registered", False):
        atexit.register(restore_all)
        _hold.registered = True
    if _console_handler is None and sys.platform == "win32":
        try:
            handler_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
            _console_handler = handler_type(lambda event: 1 if on_console_event(event) else 0)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler, True)
        except Exception:
            _console_handler = None


def _release(override):
    if override in _held:
        _held.remove(override)
