"""MAX POWER SAVING: one switch on the Diagnostics page for long lectures on battery.

Turning it on does two things:
  1. Battery-only (DC) power-plan settings go aggressive. Each setting's previous battery value
     is saved first in state/power_saver.json, and turning the switch off puts those exact
     values back. Plugged-in (AC) values are never read or written.
  2. Stray background processes are ended: helper servers left behind by old Claude sessions,
     duplicate helpers, and idle background apps (widgets, Phone Link, vendor tray apps...).
     Ended processes are not restarted when the switch goes off; they come back the way they
     normally do (the app is opened again, or the next sign-in).

Never ended, whatever the lists below say: this app (the recorder and dashboard), Claude
itself, the shell, audio, security, MSI Afterburner (it holds the GPU underclock) and any
browser window you have open. Everything here is Windows-only and does nothing elsewhere.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "state" / "power_saver.json"

# (key, subgroup GUID, setting GUID, battery value while ON, label for the page)
SETTINGS = [
    ("screen_off", "7516b95f-f776-4464-8c53-06167f40cc99", "3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e",
     60, "Screen turns off after 1 minute"),
    ("cpu_max", "54533251-82be-4824-96c1-47b60b740d00", "bc5038f7-23e0-4960-96da-33abaf5935ec",
     99, "CPU turbo boost off (max processor state 99%)"),
    ("wifi", "19cbb8fa-5279-450e-9fac-8a3d5fedd0c1", "12bbebe6-58d6-4636-95bb-3217ef867c1a",
     3, "Wi-Fi adapter at maximum power saving"),
    ("usb_suspend", "2a737441-1930-4402-8d77-b2bebba308a3", "48e6b7a6-50f5-4782-a5d4-53bb8f07e226",
     1, "USB selective suspend on"),
]

# Background apps that are safe to end at any time (process name without .exe, lower case).
BACKGROUND_APPS = [
    "nvidia app", "fvcontainer", "nvrla",                  # NVIDIA app UI and FrameView telemetry
    "igcc", "igcctray",                                    # Intel Graphics Command Center
    "widgetboard", "widgetservice", "microsoftstartfeedprovider",   # Windows widgets
    "crossdeviceservice", "crossdeviceresume", "phoneexperiencehost",  # Phone Link
    "snippingtool", "rtkuwp", "castsrv",                   # idle tools and tray apps
    "dcv2", "msi_tracefps", "ledkeeper2",                  # MSI Center app UI and helpers
    "tailscale-ipn",                                       # Tailscale tray app (not its service)
    "nahimicapo4volume", "nhnotifsys",                     # Nahimic leftovers
]
NEVER_END = {"msiafterburner", "explorer", "dwm", "audiodg", "claude", "msmpeng", "csrss",
             "winlogon", "lsass", "services", "system", "brave", "chrome", "firefox"}

# Helper servers that Claude sessions start. "always": end every copy. "unless_app_running":
# end them unless their app is open. "keep_one": keep one copy per Claude process.
HELPERS = [
    ("solidworks-mcp", "always", None),
    ("blender-mcp", "unless_app_running", "blender"),
    ("windows-mcp", "keep_one", None),
    ("desktop-commander", "keep_one", None),
]


class PowerSaverError(Exception):
    http_status = 500


def _run(args):
    """Runs a command without a console window; returns (exit code, output)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    done = subprocess.run(args, capture_output=True, text=True, timeout=20, creationflags=flags)
    return done.returncode, (done.stdout or "") + (done.stderr or "")


# --- power plan ------------------------------------------------------------------------------

def read_battery_value(sub, setting, run=_run):
    """The setting's current battery (DC) index, or None if this PC's plan doesn't have it."""
    code, out = run(["powercfg", "/query", "SCHEME_CURRENT", sub, setting])
    match = re.search(r"Current DC Power Setting Index:\s*0x([0-9a-fA-F]+)", out)
    return int(match.group(1), 16) if code == 0 and match else None


def write_battery_value(sub, setting, value, run=_run):
    code, out = run(["powercfg", "/setdcvalueindex", "SCHEME_CURRENT", sub, setting, str(int(value))])
    return code == 0


def _activate(run=_run):
    run(["powercfg", "/setactive", "SCHEME_CURRENT"])


# --- processes -------------------------------------------------------------------------------

def _protected_pids():
    """This process, its parents (the dashboard, Claude, the shell) and the recorder's tree."""
    import psutil
    protected = set()
    me = psutil.Process()
    for proc in [me, *me.parents()]:
        protected.add(proc.pid)
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            line = " ".join(proc.info["cmdline"] or [])
        except Exception:
            continue
        if str(ROOT).lower() in line.lower() and re.search(r"(main|dashboard)\.py", line):
            protected.add(proc.info["pid"])
            protected.update(child.pid for child in proc.children(recursive=True))
    return protected


def _claude_owner(proc):
    for parent in proc.parents():
        if parent.name().lower() == "claude.exe":
            return parent.pid
    return 0


def _end_tree(proc, protected):
    """Ends a process and its children; returns how many were ended."""
    import psutil
    victims = [proc, *proc.children(recursive=True)]
    victims = [v for v in victims if v.pid not in protected]
    for victim in victims:
        try:
            victim.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    gone, alive = psutil.wait_procs(victims, timeout=3)
    return len(gone)


def _helper_roots(pattern):
    """The top process of each helper server tree: the first ancestor launched by Claude
    (cmd, uv or npx wrapper), so ending it takes the whole server with it."""
    import psutil
    roots = {}
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["name"].lower() == "claude.exe":
                continue
            line = " ".join(proc.info["cmdline"] or [])
            if pattern not in line.lower():
                continue
            chain = [proc, *proc.parents()]
            names = [p.name().lower() for p in chain]
            if "claude.exe" in names:
                # The wrapper Claude launched (cmd, uv, npx): ending it ends the whole server.
                root = chain[names.index("claude.exe") - 1]
            else:
                # No Claude above it: climb only while the parents are the same helper, never
                # into whatever shell or app happened to start it.
                root = proc
                for parent in chain[1:]:
                    if pattern not in " ".join(parent.cmdline()).lower():
                        break
                    root = parent
            if root.name().lower().removesuffix(".exe") in NEVER_END:
                continue
            roots[root.pid] = root
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return list(roots.values())


def end_strays():
    """Ends stray helpers and background apps. Returns a list of plain-language lines."""
    if sys.platform != "win32":
        return ["Not on Windows: no processes ended."]
    import psutil
    protected = _protected_pids()
    report = []
    running = {p.info["name"].lower().removesuffix(".exe")
               for p in psutil.process_iter(["name"]) if p.info["name"]}

    for pattern, rule, app in HELPERS:
        roots = [r for r in _helper_roots(pattern) if r.pid not in protected]
        if rule == "unless_app_running" and app in running:
            continue
        if rule == "keep_one":
            by_owner = {}
            for root in sorted(roots, key=lambda r: r.create_time()):
                by_owner.setdefault(_claude_owner(root), []).append(root)
            roots = [extra for group in by_owner.values() for extra in group[1:]]
        ended = sum(_end_tree(root, protected) for root in roots)
        if ended:
            report.append(f"{pattern}: ended {len(roots)} helper(s) ({ended} processes)")

    # Edge in the background (no window open) only; a window means it's in use.
    edge = [p for p in psutil.process_iter(["pid", "name"]) if (p.info["name"] or "").lower() == "msedge.exe"]
    if edge and not _has_window("msedge"):
        ended = sum(_end_tree(p, protected) for p in edge if p.is_running())
        if ended:
            report.append(f"Edge running in the background: ended ({ended} processes)")

    ended, denied = {}, {}
    for proc in psutil.process_iter(["pid", "name"]):
        name = (proc.info["name"] or "").lower().removesuffix(".exe")
        if name not in BACKGROUND_APPS or name in NEVER_END or proc.info["pid"] in protected:
            continue
        label = (proc.info["name"] or name).removesuffix(".exe")
        try:
            proc.kill()
            ended[label] = ended.get(label, 0) + 1
        except psutil.AccessDenied:
            denied[label] = denied.get(label, 0) + 1
        except psutil.NoSuchProcess:
            pass
    report += [f"{label}: ended" + (f" ({n} processes)" if n > 1 else "") for label, n in ended.items()]
    report += [f"{label}: needs admin, left running" for label in denied]
    return report or ["Nothing stray was running."]


def _has_window(process_name):
    code, out = _run(["powershell", "-NoProfile", "-Command",
                      f"@(Get-Process {process_name} -ErrorAction SilentlyContinue | "
                      "Where-Object MainWindowHandle -ne 0).Count"])
    return code == 0 and out.strip().isdigit() and int(out.strip()) > 0


# --- state -----------------------------------------------------------------------------------

def _load():
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"on": False}


def _save(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


# The Diagnostics page asks for status() every 15 seconds and each value is a powercfg process, so
# they are reused for a minute. Switching always reads them again.
READ_AGAIN_SECONDS = 60
_values = {"at": None, "rows": None}
_values_lock = threading.Lock()   # a poll that began before a switch can't store its older answer


def _battery_values(run=_run, fresh=False):
    """Every setting's battery value, in SETTINGS order. Only real powercfg answers are reused."""
    if run is not _run:
        return [read_battery_value(sub, setting, run) for _, sub, setting, _, _ in SETTINGS]
    with _values_lock:
        now = time.monotonic()
        if fresh or _values["rows"] is None or now - _values["at"] >= READ_AGAIN_SECONDS:
            _values["rows"] = [read_battery_value(sub, setting, run) for _, sub, setting, _, _ in SETTINGS]
            _values["at"] = now
        return _values["rows"]


def status(run=_run, fresh=False):
    import power
    state = _load()
    rows = []
    values = _battery_values(run, fresh) if sys.platform == "win32" else [None] * len(SETTINGS)
    for (key, sub, setting, target, label), current in zip(SETTINGS, values):
        rows.append({"key": key, "label": label, "battery_value": current, "max_value": target,
                     "applied": current == target})
    return {"on": bool(state.get("on")), "since": state.get("since"),
            "on_battery": power.on_battery(), "settings": rows,
            "last_report": state.get("last_report", [])}


# The dashboard serves each request on its own thread, so two open Diagnostics tabs can switch at
# once. Every load -> snapshot -> apply -> save runs under this lock; otherwise the second "on"
# could snapshot the values the first one just applied and save those as the originals.
_transition = threading.Lock()


def turn_on(run=_run, sweep=end_strays):
    with _transition:
        return _turn_on(run, sweep)


def turn_off(run=_run):
    with _transition:
        return _turn_off(run)


def _turn_on(run, sweep):
    state = _load()
    report = []
    if not state.get("on"):
        saved = {}
        for key, sub, setting, target, label in SETTINGS:
            before = read_battery_value(sub, setting, run)
            if before is None:
                report.append(f"{label}: not available on this PC, skipped")
                continue
            saved[key] = before
        state = {"on": True, "since": time.time(), "saved": saved}
        _save(state)   # saved values are on disk before anything changes
        for key, sub, setting, target, label in SETTINGS:
            if key in saved and write_battery_value(sub, setting, target, run):
                report.append(f"{label}")
            elif key in saved:
                report.append(f"{label}: Windows refused the change")
        _activate(run)
    else:
        report.append("Already on: swept for stray processes again.")
    report.extend(sweep())
    state["last_report"] = report
    _save(state)
    return status(run, fresh=True)


def _turn_off(run):
    state = _load()
    report = []
    if not state.get("on"):
        _save({"on": False, "last_report": report})
        return status(run, fresh=True)
    by_key = {key: (sub, setting, label) for key, sub, setting, _, label in SETTINGS}
    failed = {}
    for key, before in state.get("saved", {}).items():
        if key not in by_key:
            continue
        sub, setting, label = by_key[key]
        if write_battery_value(sub, setting, before, run):
            report.append(f"{label}: restored")
        else:
            failed[key] = before
            report.append(f"{label}: could not restore; turn the switch off again to retry")
    _activate(run)
    if failed:
        # Keep the original values that didn't go back, and stay on, so turning it off again
        # retries them instead of losing them.
        _save({**state, "on": True, "saved": failed, "last_report": report})
    else:
        report.append("Ended processes stay closed until you open them again or sign in again.")
        _save({"on": False, "last_report": report})
    return status(run, fresh=True)


def set_mode(payload):
    """POST /api/power-saver: {"on": true} turns it on (or sweeps again), {"on": false} restores."""
    if not isinstance(payload.get("on"), bool):
        raise ValueError('Send {"on": true} or {"on": false}')
    if sys.platform != "win32":
        raise ValueError("Max power saving only works on Windows")
    return turn_on() if payload["on"] else turn_off()
