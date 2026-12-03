"""Keeps a lecture's last minutes safe while its formatted final save is still running.

Two safety nets for the end of a recording, added after 2026-12-03, when the laptop powered
off during the final save and the notes had to be rebuilt with --resume:

- **Draft block.** When the lid closes, the not-yet-saved transcript is written straight into
  the session's notes, unformatted, inside `<!-- quick-save:ID -->` markers, before the slow
  formatted save starts. The formatted save then goes in after it, and the draft is removed.
  If the formatted save never finishes, the raw text is still in the notes. A --resume, or a
  whole-session rewrite, replaces the session block and the draft with it.
  notes.format_and_save leaves drafts out of the "previous notes" it shows the formatter,
  which is told not to repeat that material and would otherwise drop the very text it's
  formatting.
- **Final-save markers.** `state/<recording>.final_pending.json` exists from the start of a
  recording until its final save succeeds. A marker whose recorder is no longer running
  means a session that never got its final save, and the next launch prints the exact
  --resume command for it.
"""
import json
import os
import re
import time
from pathlib import Path

from storage import atomic_write, update_session

MARKER_SUFFIX = ".final_pending.json"


def draft_markers(session_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError("Invalid session ID")
    return f"<!-- quick-save:{session_id} -->", f"<!-- /quick-save:{session_id} -->"


_DRAFT_BLOCK = re.compile(r"\n*<!-- quick-save:([A-Za-z0-9_-]+) -->.*?<!-- /quick-save:\1 -->\n?", re.S)


def without_drafts(content: str) -> str:
    """The notes with every draft block left out."""
    return _DRAFT_BLOCK.sub("\n", content) if "<!-- quick-save:" in content else content


def draft_section(session_id, session_date, text, resume_hint=""):
    start, end = draft_markers(session_id)
    words = text.split()
    paragraphs = [" ".join(words[i:i + 120]) for i in range(0, len(words), 120)]
    note = ("*Saved unformatted when the lid closed. The formatted notes replace this once they "
            "finish saving.")
    if resume_hint:
        note += f" If it's still here, rebuild them with `{resume_hint}`."
    note += "*"
    body = "\n\n".join([f"### Unformatted transcript, {session_date}", note, *paragraphs])
    return f"{start}\n{body}\n{end}"


def write_draft(notes_path, class_code, class_title, session_id, session_date, text, resume_hint="") -> bool:
    """Writes (or replaces) this session's draft at the end of its notes. Never raises."""
    if not text or not text.strip():
        return False
    try:
        path = Path(notes_path)
        existing = path.read_text(encoding="utf-8") if path.exists() else ""
        content = remove_from(existing, session_id) if existing else f"# {class_title} ({class_code})\n\n"
        updated = update_session(content, session_id,
                                 draft_section(session_id, session_date, text, resume_hint))
        atomic_write(path, updated, expected=existing)
        return True
    except Exception:
        return False


def remove_from(content, session_id):
    start, end = draft_markers(session_id)
    pattern = re.compile(r"\n*" + re.escape(start) + r".*?" + re.escape(end) + r"\n*", re.S)
    # Only the blank lines around the draft are tidied; the rest of the file is left as it is.
    return pattern.sub(lambda m: "\n\n" if m.start() and m.end() < len(content) else "\n", content)


def remove_draft(notes_path, session_id) -> bool:
    """Removes this session's draft, if there is one. True if the notes have none now."""
    try:
        path = Path(notes_path)
        if not path.exists():
            return True
        existing = path.read_text(encoding="utf-8")
        if draft_markers(session_id)[0] not in existing:
            return True
        updated = remove_from(existing, session_id)
        atomic_write(path, updated, expected=existing)
        return True
    except Exception:
        return False


def has_draft(notes_path, session_id) -> bool:
    try:
        return draft_markers(session_id)[0] in Path(notes_path).read_text(encoding="utf-8")
    except OSError:
        return False


# --- final-save markers ----------------------------------------------------------------------

def marker_path(wav_path):
    wav_path = Path(wav_path)
    return wav_path.with_name(wav_path.stem + MARKER_SUFFIX)


def mark_final_save_pending(wav_path):
    try:
        try:
            import psutil
            started = psutil.Process().create_time()
        except Exception:
            started = None
        atomic_write(marker_path(wav_path), json.dumps({
            "wav": str(wav_path), "pid": os.getpid(), "process_started": started, "created_at": time.time(),
        }, indent=2), backup=False)
    except Exception:
        pass


def mark_final_save_done(wav_path):
    try:
        marker_path(wav_path).unlink(missing_ok=True)
    except OSError:
        pass


def _recorder_alive(saved) -> bool:
    pid, started = saved.get("pid"), saved.get("process_started")
    if not isinstance(pid, int) or pid == os.getpid():
        return False
    try:
        import psutil
        now_started = psutil.Process(pid).create_time()
    except Exception:
        return False
    return started is None or abs(now_started - started) < 2.0


def unfinished_sessions(state_dir):
    """Recordings whose final save never happened, oldest first: [(stem, recording path)].
    Markers for recordings that no longer exist (pruned) are deleted."""
    found = []
    for marker in sorted(Path(state_dir).glob("*" + MARKER_SUFFIX)):
        stem = marker.name[: -len(MARKER_SUFFIX)]
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if isinstance(saved, dict) and _recorder_alive(saved):
            continue
        recording = next((p for p in (marker.with_name(stem + ".wav"), marker.with_name(stem + ".ogg"),
                                      marker.with_name(stem + "_raw.txt")) if p.exists()), None)
        if recording is None:
            marker.unlink(missing_ok=True)
            continue
        found.append((stem, recording))
    return found
