"""Per-lecture log of audio capture gaps: state/capture_gaps.jsonl, one JSON object per line.

  {"session": "BIOL_1440_20261203_124303", "kind": "gap", "at": 1796325293.1,
   "time": "13:14:53", "offset_seconds": 1910.4}
  {"session": "BIOL_1440_20261203_124303", "kind": "summary", "at": ..., "gaps": 46,
   "audio_seconds": 2462.0, "wall_seconds": 2457.6, "drift_seconds": -4.4}

A gap is WASAPI's data-discontinuity flag: the capture couldn't keep up for a moment and
Windows dropped some audio. Windows doesn't say how much. "time" is the clock time, the same
clock the transcript's timestamps use, and "offset_seconds" is how far into the recording that
is, so a gap can be found in the notes and the WAV.

The summary is written when capture stops. drift_seconds is the wall-clock time the recording
covered minus the audio it holds. Lost audio pushes it up. A device that stalls without
reporting a gap pushes it down, because soundcard fills the silence it waited through with
zeros. It's a rough cross-check (about +-0.5 s), not an exact count of what was lost.

status.json only ever holds the current lecture; this file keeps every lecture's gaps so they
can be compared. Writing to it must never disturb a recording, so every error is swallowed.
"""
import json
import time
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "state" / "capture_gaps.jsonl"


def _append(entries):
    try:
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # a diagnostics log must never stop the recording


def gap_entries(session_id, gap_times, session_start):
    return [{"session": session_id, "kind": "gap", "at": round(at, 3),
             "time": time.strftime("%H:%M:%S", time.localtime(at)),
             "offset_seconds": round(max(0.0, at - session_start), 1)}
            for at in gap_times]


def record_gaps(session_id, gap_times, session_start):
    """Logs gaps (wall-clock times); returns their log entries for the caller to describe."""
    entries = gap_entries(session_id, gap_times, session_start)
    if entries:
        _append(entries)
    return entries


def record_summary(session_id, gaps, audio_seconds, wall_seconds, now=None):
    entry = {"session": session_id, "kind": "summary", "at": round(time.time() if now is None else now, 3),
             "gaps": int(gaps), "audio_seconds": round(audio_seconds, 1),
             "wall_seconds": round(wall_seconds, 1), "drift_seconds": round(wall_seconds - audio_seconds, 1)}
    _append([entry])
    return entry


def describe(entries):
    """'at 13:14:53 (31:50 into the recording)' for the first of a batch of gap entries."""
    if not entries:
        return ""
    minutes, seconds = divmod(int(entries[0]["offset_seconds"]), 60)
    return f"at {entries[0]['time']} ({minutes}:{seconds:02d} into the recording)"


def summaries(path=None):
    """{session id: its summary entry}, for comparing lectures. Unreadable lines are skipped."""
    found = {}
    try:
        lines = (path or LOG_PATH).read_text(encoding="utf-8").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("kind") == "summary" and entry.get("session"):
            found[entry["session"]] = entry
    return found
