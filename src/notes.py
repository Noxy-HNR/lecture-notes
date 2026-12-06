"""Turns a raw transcript into clean notes and appends them to that class's notes file.

Formatting is tried in this order:
  1. Claude Code CLI (`claude -p`) - uses your logged-in Pro/Max subscription,
     no per-token API billing.
  2. Claude API (`ANTHROPIC_API_KEY`) - only used if the CLI isn't available/logged in.
  3. Local, dependency-free formatter - used if we're offline or both of the above fail.
"""
import difflib
from performance import stage
import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from storage import atomic_write, update_session, session_bounds, session_markers, dedupe_day_headings
import gpu_formatter
import local_formatter
import quick_save
import vocab as vocab_module

NOTES_DIR = Path(__file__).resolve().parent.parent / "notes"
NOTES_DIR.mkdir(exist_ok=True)

CLAUDE_MODEL = "claude-sonnet-5-5"
TAIL_CONTEXT_CHARS = 3000  # how much of the existing notes file we show Claude for continuity
CLI_TIMEOUT_SECONDS = 180

# Native installer (irm https://claude.ai/install.ps1 | iex) puts it here; also check PATH.
_FALLBACK_CLI_PATH = Path.home() / ".local" / "bin" / "claude.exe"

# Real, observed bug: without this, `claude -p` sometimes decides to act as a full agentic
# coding session instead of a plain text-completion call - exploring the project with
# Read/Glob to figure out "the right file" and attempting to Write directly to it, rather
# than returning the notes as its response text (which is all _try_claude_cli_format
# actually asked for - the whole prompt is self-contained, no exploration is ever needed).
# Headless (-p) mode can't interactively grant that Write permission, so it prints an
# "I need your approval to write to <file>" explanation as its answer instead of the
# notes - which then gets saved verbatim as if it were real content. Denying every tool
# forces a plain text response every time, which is the only thing this call ever wanted.
_CLI_NO_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebFetch", "WebSearch",
                 "NotebookEdit", "Task", "TodoWrite", "Agent", "ExitPlanMode")


def _find_claude_cli() -> str | None:
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    if _FALLBACK_CLI_PATH.exists():
        return str(_FALLBACK_CLI_PATH)
    return None


def cli_available() -> bool:
    return _find_claude_cli() is not None


def notes_path(class_code: str) -> Path:
    safe = class_code.replace(" ", "_")
    return NOTES_DIR / f"{safe}.md"


def _read_existing(class_code: str) -> str:
    p = notes_path(class_code)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _build_proofread_prompt(class_title: str, class_code: str, transcript: str) -> str:
    terms = vocab_module.terms_for_class(class_code)
    glossary_line = ("Known vocabulary for this class (fix mis-transcriptions toward these "
                      f"when it's clearly the intended word): {', '.join(terms)}\n\n") if terms else ""
    return f"""You are proofreading a raw speech-to-text transcript of a college lecture
for {class_title} ({class_code}). This is a cleanup pass only, not a rewrite.

{glossary_line}Fix ONLY:
- spelling and punctuation
- obvious speech-to-text mis-hearings (e.g. a mangled technical/Latin term that clearly
  should be a real word given context)
- grammar, without changing meaning

Do NOT:
- summarize, shorten, or reword for style
- remove content, even filler-sounding statements, unless it's pure stutter/repetition noise
- add any information that wasn't said

If a sentence contains a claim that seems factually off (likely because a word was
mis-transcribed into something that doesn't make sense, e.g. a garbled term produced a
statement that contradicts basic facts about the subject), do NOT silently correct the
claim itself - leave the sentence as transcribed but append an inline flag right after it:
" [FLAG: possible transcription error - please verify]". Only use this flag when something
looks like a transcription artifact, not just because a claim is debatable or you're unsure.

Transcript (may contain "[Speaker N]" tags marking different speakers - keep those tags
exactly as-is, do not remove or move them):
---
{transcript}
---

Output ONLY the corrected transcript text, same structure/tags, no preamble or explanation.
"""


_NOTES_FIDELITY_RULES = """- Preserve every stated fact, negation, qualifier, and uncertainty.
- Preserve the scope of quantities exactly as stated. If it is ambiguous, retain
  the source wording instead of inferring rates, totals, or counts per person/item.
- Do not add factual assertions to explain compliance with these instructions,
  including assertions about how many readings were taken or how a measurement
  was obtained unless the transcript supplies them.
- Supplementary definitions may explain a mentioned term, but must not invent
  an experimental setup, an unreported measurement, or a causal explanation.
"""


def _build_notes_prompt(class_title: str, class_code: str, session_date: str,
                         transcript: str, prior_tail: str) -> str:
    return f"""You are turning a cleaned-up speech-to-text lecture transcript into clean study notes.

Class: {class_title} ({class_code})
Date: {session_date}

Here is the END of the notes file from previous lectures, for context and continuity
(do not repeat this material, just use it to stay consistent and to note connections
when today's material clearly builds on it):
---
{prior_tail if prior_tail else "(no previous notes yet for this class)"}
---

Here is today's transcript to turn into notes. It may contain "[Speaker N]" tags if multiple
speakers were detected (diarization) - if present, treat the speaker who talks the most as
the instructor, and any back-and-forth with other speakers as Q&A: pull those into their own
"### Q&A" section formatted as "**Q (Student):** ..." / "**A (Instructor):** ...", separate
from the main lecture content, rather than interleaving them into the regular notes. If no
speaker tags are present, treat it as one continuous lecture.

It may also contain inline "[FLAG: possible transcription error - please verify]" markers from
an earlier proofreading pass - preserve these flags on the relevant point in the notes (e.g. as
a trailing "⚠️ *verify*" note) rather than silently dropping them; don't invent flags of your own.
---
{transcript}
---

Write clean, well-organized markdown notes for TODAY's lecture only. These are STUDY
NOTES a student reviews later to learn the material - not a recap/summary of the class
session itself. Requirements:
- Start with a level-2 heading: "## {session_date}"
- State the actual content directly and factually: "**Amygdala**: part of the limbic
  system, handles fear responses" - NOT "The professor discussed the amygdala and its
  role in fear responses" or "We covered how the amygdala relates to emotion." Avoid
  any "recap" framing ("today we learned...", "the lecture covered...", "discussion
  of..."). If the instructor themselves recaps or summarizes something mid-lecture,
  still extract and state the underlying facts directly - don't write a summary of a
  summary.
- Use bullet points and sub-bullets for concepts, bold key terms
- Fix obvious speech-to-text errors and filler words, but don't invent content that wasn't said
{_NOTES_FIDELITY_RULES}
- Group related points under short level-3 headings if the lecture covered multiple topics
- Where a technical term or concept is mentioned but not fully explained in the transcript,
  you may add a brief one-line background definition from general knowledge of the subject
  to make the notes more self-contained and useful for studying - but clearly mark any such
  addition as supplementary, e.g. "*(background: ...)*", so it's never confused with
  something the instructor actually said. Only add these where they'd genuinely help
  comprehension of an under-explained term, not for every term that appears.
- If something clearly connects to previous material, add a brief note like "*(builds on ...)*"
- Do not include a preamble or explanation, output only the markdown notes section
"""


# Phrases that mean the model replied ABOUT the task instead of doing it - asking for
# permission, offering to proceed, describing what it would write. Every call in this
# module asks for content directly (notes, a corrected transcript, a study guide, JSON),
# so none of them should ever come back as a message to the user.
_CHATTER_PHRASES = (
    "grant permission", "needs your approval", "need your approval",
    "let me know if", "i'll proceed", "i will proceed", "would you like me to",
    "i've drafted", "i have drafted", "ready to write", "shall i",
    # Found later, already sitting in real WRTG 1310 notes: "I need permission to write
    # to that file - please approve the write when prompted...". A grep for "approval"
    # and "grant permission" missed it because it says "approve"/"I need permission",
    # which is why the phrase list is matched against a guard rather than trusted as an
    # exhaustive list of everything a model might say.
    "i need permission", "approve the write", "permission to write",
)


def _looks_like_assistant_chatter(text: str) -> bool:
    """Catches a real, confirmed failure: `claude -p` sometimes decides to act as an
    agent, tries to write the file itself, hits a permission gate it can't clear
    headlessly, and returns "I've drafted ... please grant permission to write to
    notes/BIOL_1440.md" as its answer. That text was then saved verbatim as if it were
    the lecture notes, and a whole lecture's content was lost until it was recovered
    from audio. --disallowedTools now prevents the cause; this catches the shape of the
    failure regardless of cause, so it can't silently reach a file again.

    Deliberately requires BOTH a permission/offer phrase AND an absence of markdown
    structure: real notes are full of bullets and headings, and a lecture could
    legitimately quote an instructor saying something like "let me know if...". Needing
    both keeps this from rejecting genuine content."""
    lowered = text.lower()
    if not any(phrase in lowered for phrase in _CHATTER_PHRASES):
        return False
    has_structure = any(line.lstrip().startswith(("-", "*", "#")) for line in text.splitlines())
    return not has_structure


last_cli_failure: str | None = None  # why the most recent CLI call returned None (None after a success)

_SEARCH_SYSTEM = (
    "Use web search to find exactly what the user asks for. Only report results you actually "
    "found in search results; never guess or reconstruct a URL. Reply only in the format requested."
)

# Claude CLI effort. Always high, passed explicitly, for note saves in the recorder. Only a lesson
# build can choose otherwise (the Lessons page's model, effort and fast-mode choices; a builder
# process sets claude_model, claude_effort and claude_fast once, for itself). Note saves never use
# fast mode (it bills as extra usage rather than the subscription's limits).
CLAUDE_EFFORTS = ("high", "medium", "low")
DEFAULT_CLAUDE_EFFORT = "high"
claude_effort = DEFAULT_CLAUDE_EFFORT
# The models the Lessons page offers. Note saves always use CLAUDE_MODEL; a lesson builder process
# sets claude_model (and claude_fast) once, for itself only.
CLAUDE_MODELS = {"claude-sonnet-5-5": "Claude Sonnet 5.5", "claude-opus-5-5": "Claude Opus 5.5",
                 "claude-haiku-5-5": "Claude Haiku 5.5"}
claude_model = CLAUDE_MODEL
# Claude Code's fast mode (the `fastMode` setting): faster output, billed as extra usage beyond the
# plan. Off unless a lesson build turns it on.
claude_fast = False

_FORMATTER_SYSTEM = (
    "Transform only the supplied lecture material into the requested artifact. "
    "Return the artifact alone, with no preface. Preserve quantities, units, scope, "
    "negation, questions and answers, quiz cues, and explicit uncertainty flags. "
    "Never invent missing context or silently repair uncertain scientific claims. "
    "Follow the source-fidelity rules and output contract in the user prompt."
)


def _try_claude_cli_format(prompt: str, timeout: int = CLI_TIMEOUT_SECONDS,
                           web_search: bool = False) -> str | None:
    """Returns clean markdown via the Claude Code CLI (subscription usage), or None if unusable.
    `timeout` is only raised by long one-off jobs (lessons); note saves keep the default.
    When it returns None the reason is left in `last_cli_failure`, so a caller that has no
    fallback can say what actually went wrong instead of guessing.
    `web_search` lets this one call use the WebSearch tool (and no other tool), with a system
    prompt for finding things rather than the formatter's; lessons use it to find video clips."""
    global last_cli_failure
    last_cli_failure = None
    cli = _find_claude_cli()
    if not cli:
        last_cli_failure = "the Claude CLI isn't installed (claude.exe was not found)"
        return None
    try:
        # Bare mode bypasses the normal subscription authentication on this CLI.
        # Use it only when explicitly configured for an independently authenticated job.
        bare = ["--bare"] if os.environ.get("NOTE_RECORDER_CLAUDE_BARE") == "1" else ["--safe-mode"]
        effort = claude_effort if claude_effort in CLAUDE_EFFORTS else DEFAULT_CLAUDE_EFFORT
        model = claude_model if claude_model in CLAUDE_MODELS else CLAUDE_MODEL
        fast = ["--settings", json.dumps({"fastMode": True})] if claude_fast else []
        result = subprocess.run(
            [cli, "-p", "--model", model, "--effort", effort, *bare, *fast,
             *(["--tools", "WebSearch", "--allowedTools", "WebSearch"] if web_search else ["--tools", ""]),
             "--system-prompt", _SEARCH_SYSTEM if web_search else _FORMATTER_SYSTEM, "--no-session-persistence",
             "--disallowedTools", " ".join(t for t in _CLI_NO_TOOLS if not (web_search and t == "WebSearch"))],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()[-300:]
            # The usage-limit line can be on stdout while stderr holds something unrelated, or
            # earlier than the last 300 characters: keep it, the lesson fallback looks for it.
            limit = next((line.strip() for line in f"{result.stderr}\n{result.stdout}".splitlines()
                          if is_usage_limit(line)), "")
            if limit and limit not in detail:
                detail = f"{limit} | {detail}" if detail else limit
            last_cli_failure = f"the Claude CLI exited with code {result.returncode}" + (f": {detail}" if detail else "")
            return None
        text = result.stdout.strip()
        if not text:
            last_cli_failure = "the Claude CLI returned an empty reply"
            return None
        if _looks_like_assistant_chatter(text):
            last_cli_failure = f"the Claude CLI replied with a message instead of the content: {text[:200]!r}"
            return None  # treated exactly like a failed call, so the caller falls through
        return text
    except subprocess.TimeoutExpired:
        last_cli_failure = f"the Claude CLI did not finish within {timeout // 60} minutes"
        return None
    except Exception as error:
        # CLI not logged in, offline, etc. -> fall back.
        last_cli_failure = f"the Claude CLI could not be run ({type(error).__name__}: {error})"
        return None


API_MAX_TOKENS = 16000  # the most a non-streaming request should ask for (larger needs streaming)

# A whole-lecture rewrite (7-8k words) normally takes Claude 1-2 minutes, but now and then a
# call just hangs: one rewrite sat until the 3-minute limit, and the immediate retry of the
# same prompt finished in 87 s. So longer transcripts get proportionally longer, and a call
# that timed out gets one more try before the notes fall back to a local formatter.
CLI_SECONDS_PER_WORD = 0.02      # +20 s per 1000 words on top of CLI_TIMEOUT_SECONDS
CLI_TIMEOUT_RETRIES = 1


def cli_timeout_for(text: str) -> int:
    return CLI_TIMEOUT_SECONDS + int(len(text.split()) * CLI_SECONDS_PER_WORD)


def _claude(prompt: str, timeout: int | None = None) -> str | None:
    """CLI (retried once if it timed out), then the API. None when neither produced anything."""
    timeout = timeout or cli_timeout_for(prompt)
    for attempt in range(1 + CLI_TIMEOUT_RETRIES):
        text = _try_claude_cli_format(prompt, timeout=timeout)
        if text is not None:
            return text
        if not (last_cli_failure or "").startswith("the Claude CLI did not finish"):
            break  # not signed in, not installed, a refusal: trying again won't change it
    return _try_claude_api_format(prompt)


def _try_claude_api_format(prompt: str, max_tokens: int = API_MAX_TOKENS) -> str | None:
    """Returns clean markdown via the Anthropic API, or None if the API isn't usable right now.
    A reply that was cut off at max_tokens (or declined) also counts as unusable: saved, a
    truncated reply would replace a whole session's notes with the first part of them."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
    except ImportError:
        return None

    try:
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=claude_model if claude_model in CLAUDE_MODELS else CLAUDE_MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason in ("max_tokens", "refusal"):
            return None
        text = "".join(block.text for block in resp.content if block.type == "text").strip()
        if not text or _looks_like_assistant_chatter(text):
            return None
        return text
    except Exception:
        # Offline, invalid key, rate-limited, etc. -> fall back to local formatting.
        return None


def _local_format(class_title: str, session_date: str, transcript: str, class_code: str,
                  reason: str | None = None) -> str:
    """Dependency-free fallback: heuristic topic grouping, bullets, key-term bolding,
    and fuzzy glossary correction (no proofreading pass - that needs an LLM). `reason` is
    written under the heading: why the better formatters weren't used."""
    return local_formatter.format_transcript(class_title, session_date, transcript, class_code, reason=reason)


# Why the last format_and_save() fell back from Claude (and from the local model), in plain
# words; None when Claude wrote the notes or a fallback was the chosen mode.
last_fallback_reason = None


# A subscription's usage limit, in either CLI's failure. Claude: "You've hit your limit · resets
# 3pm", "You've hit your 5-hour limit", "... weekly limit" (older: "Claude AI usage limit
# reached"). Codex: "You've hit your usage limit ... try again at 3:52 PM". A short "rate limit"
# isn't one.
_USAGE_LIMIT_RE = re.compile(r"hit your .*limit|usage limit", re.I)


def is_usage_limit(failure: str | None) -> bool:
    return bool(failure and _USAGE_LIMIT_RE.search(failure))


def claude_failure_summary(failure: str | None) -> str:
    """The CLI's failure in a few words: the usage-limit message is the common one."""
    if not failure:
        return "Claude couldn't be reached"
    if is_usage_limit(failure):
        reset = re.search(r"resets\s+([^()·]+?)\s*(?:\(|$)", failure)
        return "Claude's usage limit was reached" + (f" (resets {reset.group(1).strip()})" if reset else "")
    return "Claude couldn't be reached: " + failure.removeprefix("the Claude CLI ").strip()


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-]+")


def _detect_corrections(original: str, corrected: str) -> set[str]:
    """Word-level diff between the raw and proofread transcript, returning the set of
    "corrected-to" words where the change looks like a mis-transcription fix (the old
    and new words are similar enough to plausibly be the same word) rather than a
    genuine reword/edit - candidates to persist into vocab.json so the heuristic/local
    formatters catch the same term next time without needing the CLI/API. Deliberately
    conservative (single-word replacements only, similarity-gated, min length 5) to
    avoid learning junk from ordinary proofreading edits."""
    orig_words = _WORD_RE.findall(original)
    corr_words = _WORD_RE.findall(corrected)
    matcher = difflib.SequenceMatcher(a=[w.lower() for w in orig_words], b=[w.lower() for w in corr_words])

    candidates = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace" or i2 - i1 != 1 or j2 - j1 != 1:
            continue
        old_word, new_word = orig_words[i1], corr_words[j1]
        if len(new_word) < 5:
            continue
        similarity = difflib.SequenceMatcher(a=old_word.lower(), b=new_word.lower()).ratio()
        if 0.6 <= similarity < 1.0:
            candidates.add(new_word)
    return candidates


def _build_combined_prompt(class_title: str, class_code: str, session_date: str,
                            transcript: str, prior_tail: str) -> str:
    """Proofreading and notes instructions in one call. Used for the final diarized
    save; ordinary saves retain the two-pass default. Outputs need source-fidelity
    evaluation before changing that default. Vocabulary auto-learning is disabled."""
    terms = vocab_module.terms_for_class(class_code)
    glossary_line = ("Known vocabulary for this class (fix mis-transcriptions toward these "
                      f"when it's clearly the intended word): {', '.join(terms)}\n\n") if terms else ""
    return f"""You are turning a raw speech-to-text lecture transcript into clean study notes.
Class: {class_title} ({class_code})
Date: {session_date}

{glossary_line}First, silently account for transcription noise as you read the transcript below -
fix obvious spelling/mis-hearings (e.g. a mangled technical/Latin term that clearly should
be a real word given context) and grammar in your head, without changing meaning - but do
NOT output a corrected transcript; go straight to writing the final notes as described below.
If a specific claim in the transcript seems factually off in a way that looks like it's
caused by a transcription error (a garbled term producing something that contradicts basic
facts about the subject), keep your best-guess correction in the notes but append "⚠️
*verify*" right after that point - only for likely transcription artifacts, not because a
claim is merely debatable.

Here is the END of the notes file from previous lectures, for context and continuity
(do not repeat this material, just use it to stay consistent and to note connections
when today's material clearly builds on it):
---
{prior_tail if prior_tail else "(no previous notes yet for this class)"}
---

Here is today's transcript. It may contain "[Speaker N]" tags if multiple speakers were
detected (diarization) - if present, treat the speaker who talks the most as the instructor,
and any back-and-forth with other speakers as Q&A: pull those into their own "### Q&A"
section formatted as "**Q (Student):** ..." / "**A (Instructor):** ...", separate from the
main lecture content, rather than interleaving them into the regular notes. If no speaker
tags are present, treat it as one continuous lecture.
---
{transcript}
---

Write clean, well-organized markdown notes for TODAY's lecture only. These are STUDY
NOTES a student reviews later to learn the material - not a recap/summary of the class
session itself. Requirements:
- Start with a level-2 heading: "## {session_date}"
- State the actual content directly and factually: "**Amygdala**: part of the limbic
  system, handles fear responses" - NOT "The professor discussed the amygdala and its
  role in fear responses" or "We covered how the amygdala relates to emotion." Avoid
  any "recap" framing ("today we learned...", "the lecture covered...", "discussion
  of..."). If the instructor themselves recaps or summarizes something mid-lecture,
  still extract and state the underlying facts directly - don't write a summary of a
  summary.
- Use bullet points and sub-bullets for concepts, bold key terms
- Don't invent content that wasn't said, and don't drop content just because it's long -
  this may be a full lecture's worth of material, cover all of it
{_NOTES_FIDELITY_RULES}
- Preserve existing inline "[FLAG: possible transcription error - please verify]"
  markers on their associated claim, as a trailing "⚠️ *verify*" note.
- Group related points under short level-3 headings for each topic covered
- Where a technical term or concept is mentioned but not fully explained in the transcript,
  you may add a brief one-line background definition from general knowledge of the subject
  to make the notes more self-contained and useful for studying - but clearly mark any such
  addition as supplementary, e.g. "*(background: ...)*", so it's never confused with
  something the instructor actually said. Only add these where they'd genuinely help
  comprehension of an under-explained term, not for every term that appears.
- If something clearly connects to previous material, add a brief note like "*(builds on ...)*"
- Do not include a preamble or explanation, output only the markdown notes section
"""


def _proofread(class_title: str, class_code: str, transcript: str) -> str:
    """Runs the transcript through a proofread/flag pass via CLI or API. Returns the
    original transcript unchanged if neither is available (local-only mode).
    Vocabulary corrections are not learned automatically."""
    prompt = _build_proofread_prompt(class_title, class_code, transcript)
    cleaned = _claude(prompt)
    # Automatic vocabulary learning from this diff is deliberately OFF. It ran for two
    # weeks and mostly learned ordinary words ("really", "morning", "shark") plus
    # confident mis-corrections ("R-isomer", "antiemetic" in a lecture about anions and
    # cations). Those went straight back into the transcription prompt, and a side-by-side
    # test on real lectures caught a model writing "an R-isomer or an antiemetic" where
    # the lecturer said "an anion or a cation". Terms now only enter vocab.json by hand or
    # through the corrections review, where a person has confirmed them.
    return cleaned or transcript


FORMATTING_MODES = ("auto", "local", "heuristic")
KEPT_EXISTING = "kept"  # format_and_save's method when it left the session's notes untouched
METHOD_RANK = {"local": 1, "gpu": 2, "api": 3, "cli": 3}  # heuristic < local model < Claude
HEURISTIC_MARKER = "*(auto-formatted locally"  # the heuristic formatter's note under its heading
# auto:      CLI -> API -> GPU model -> heuristic (default - best available each step)
# local:     GPU model -> heuristic only (no network calls - CLI/API never contacted)
# heuristic: heuristic only (no LLM anywhere - fastest, fully deterministic)


def format_and_save(class_code: str, class_title: str, transcript: str,
                     session_date: str | None = None, mode: str = "auto",
                     combine_proofread: bool = False, session_id: str | None = None,
                     replace_session: bool = False, existing_method: str | None = None) -> tuple[Path, str]:
    """Formats `transcript` into notes and appends them to notes/<CODE>.md. Returns the file path.
    `mode` controls which formatting tiers are allowed - see FORMATTING_MODES above.
    `combine_proofread`: do proofreading + notes-formatting as one CLI/API call instead
    of two sequential ones (see _build_combined_prompt) - worth it for a large,
    latency-sensitive transcript (e.g. the full-session-diarization save at Ctrl+C),
    available for comparison on normal saves; vocabulary auto-learning is disabled.
    `existing_method` (with replace_session): the best formatter that already wrote this
    session's notes ("cli", "api", "gpu" or "local"). If the rewrite only reaches a lower tier
    (heuristic bullets replacing model notes, or the local model replacing Claude's), the
    existing notes are left as they are and KEPT_EXISTING is returned. The end-of-lecture
    rewrites pass it; a --resume recovery doesn't, since there the existing notes are the
    incomplete part."""
    global last_fallback_reason
    if mode not in FORMATTING_MODES:
        raise ValueError(f"Unknown formatting mode {mode!r}, expected one of {FORMATTING_MODES}")
    last_fallback_reason = None
    reasons = []
    if not session_date:
        now = datetime.now()
        session_date = f"{now.strftime('%A, %B')} {now.day}, {now.strftime('%Y')}"
    transcript = transcript.strip()
    if not transcript:
        return notes_path(class_code), "none"

    existing = _read_existing(class_code)
    # A lid-close draft (quick_save.py) is this same transcript unformatted; shown as "previous
    # notes, do not repeat" it could make the formatter drop the text it's meant to format.
    prior_tail = quick_save.without_drafts(existing)[-TAIL_CONTEXT_CHARS:] if existing else ""

    section = None
    method = None

    if mode == "auto":
        if combine_proofread:
            prompt = _build_combined_prompt(class_title, class_code, session_date, transcript, prior_tail)
        else:
            with stage('proofreading'):
                proofread_transcript = _proofread(class_title, class_code, transcript)
            prompt = _build_notes_prompt(class_title, class_code, session_date, proofread_transcript, prior_tail)
        with stage('format_cli'):
            for attempt in range(1 + CLI_TIMEOUT_RETRIES):
                section = _try_claude_cli_format(prompt, timeout=cli_timeout_for(prompt))
                if section is not None or not (last_cli_failure or "").startswith("the Claude CLI did not finish"):
                    break
        method = "cli"
        if section is None:
            with stage('format_api'):
                section = _try_claude_api_format(prompt)
            method = "api"
        if section is None:
            reasons.append(claude_failure_summary(last_cli_failure))

    # Rewriting a session whose notes came from a better formatter: a tier that can't beat
    # them would be thrown away (KEPT_EXISTING below), so it isn't run at all. Running the
    # local model for a rewrite that Claude already wrote once took 13 minutes for nothing.
    floor = METHOD_RANK.get(existing_method, 0) if (replace_session and session_id and existing_method) else 0
    if section is None and floor and session_bounds(_read_existing(class_code), session_id):
        if METHOD_RANK["gpu"] < floor:
            return notes_path(class_code), KEPT_EXISTING

    # An NPU tier (Phi-3.5-mini via OpenVINO) was tried here first and rolled back: on
    # the real pipeline it produced degenerate repetition with default decoding, and
    # hallucinated/incoherent rambling once repetition_penalty was added to fix that.
    # This GPU tier (Qwen2.5-3B via llama.cpp/CUDA, actually reaching the discrete GPU
    # unlike OpenVINO's Intel-only "GPU" device) has been reliable in testing for this
    # per-chunk task specifically - see gpu_formatter.py for the full story.
    if section is None and mode in ("auto", "local"):
        with stage('format_local_gpu'):
            section = gpu_formatter.format_transcript(class_title, session_date, transcript)
        if section is not None:
            # Smaller model than Claude, inconsistently catches mis-transcribed
            # vocabulary - run the same fuzzy glossary fix-up the heuristic formatter
            # uses, as a safety net.
            section = local_formatter.correct_with_glossary(section, class_code)
        else:
            why = gpu_formatter.last_failure() or "it produced no notes"
            reasons.append("the local model was skipped: " + why)
        method = "gpu"

    if (section is None and floor > METHOD_RANK["local"]
            and session_bounds(_read_existing(class_code), session_id)):
        return notes_path(class_code), KEPT_EXISTING  # heuristic bullets would lose to them too

    last_fallback_reason = "; ".join(reasons) or None
    if section is None:
        section = _local_format(class_title, session_date, transcript, class_code, last_fallback_reason)
        method = "local"

    path = notes_path(class_code)
    existing = _read_existing(class_code)  # re-read after the potentially slow formatter
    if (replace_session and session_id and existing_method
            and METHOD_RANK.get(method, 0) < METHOD_RANK.get(existing_method, 0)
            and session_bounds(existing, session_id)):
        return path, KEPT_EXISTING
    before_save = existing
    if not existing:
        existing = f"# {class_title} ({class_code})\n\n"
    if session_id:
        updated = update_session(existing, session_id, section, replace=replace_session)
    else:
        updated = existing.rstrip() + "\n\n" + section.strip() + "\n"
    updated = dedupe_day_headings(updated)
    atomic_write(path, updated, expected=before_save)
    return path, method


def _build_condense_prompt(class_title: str, class_code: str, session_markdown: str,
                           lecture_day: str | None = None) -> str:
    heading_rule = (f'- Produce exactly ONE heading, "## {lecture_day}" (this lecture\'s date; use it exactly '
                    "as written, even if the notes below don't repeat it)"
                    if lecture_day else
                    '- Produce exactly ONE "## <date>" heading (reuse the date already present, don\'t invent one)')
    return f"""You are reviewing the notes generated during ONE lecture recording session for
{class_title} ({class_code}) and cleaning them up before they're finalized. During the session,
notes may have been saved multiple times (autosaves), which can result in:
- multiple separate date headings for what is really the same lecture
- duplicate or near-duplicate bullet points repeated across those saves
- formatting inconsistencies (inconsistent heading levels, stray bullets, broken markdown)
- leftover raw/unformatted transcript fragments that never got cleaned up
- inline "[FLAG: possible transcription error - please verify]" or "⚠️ verify" markers

Your job: merge everything below into ONE clean, well-organized section for this lecture.

Requirements:
{heading_rule}
- Merge duplicate/overlapping points into a single clean bullet - don't just concatenate them
- Fix any broken markdown (unclosed bold/italic, inconsistent bullet indentation/nesting,
  stray or misapplied headings)
- If you find text that still looks like an unformatted raw transcript fragment (run-on
  sentences, filler words, no bullet structure), reformat it into proper notes rather than
  leaving it as-is
- Preserve any "⚠️ verify" / "[FLAG: ...]" markers on the specific point they were attached
  to - don't drop them, but you may reword the surrounding sentence for clarity
- Keep an existing "### Q&A" section as its own section if present, cleaned up the same way
- Don't invent content that wasn't in the original notes below
- Output ONLY the final markdown for this section, no preamble or explanation

Notes to clean up:
---
{session_markdown}
---
"""


def study_guide_path(class_code: str) -> Path:
    safe = class_code.replace(" ", "_")
    return NOTES_DIR / f"{safe}_study_guide.md"


def _build_study_guide_prompt(class_title: str, class_code: str, all_notes: str) -> str:
    return f"""You are building a consolidated exam-prep study guide for {class_title} ({class_code})
from that class's full set of per-lecture notes below, spanning the whole semester so far.

This is NOT a lecture-by-lecture recap - a student should be able to read only this
document and have everything they need to review for an exam, without needing to
revisit the individual lecture notes it was built from.

Requirements:
- Organize by TOPIC/THEME across the whole semester, not by date or lecture session -
  merge related material from different lectures under the same heading (e.g. if
  "memory" came up across three separate lectures, it should appear once, combined)
- Use level-2 headings ("## <topic>") for major topics, with bullet points and
  sub-bullets underneath; bold key terms
- State facts directly, the way a study guide would ("**Amygdala**: part of the limbic
  system, handles fear responses"), not as a recap of what was taught or when
- Where the same concept was covered more than once across lectures (recapped, revisited,
  or built upon), merge those into one clean, complete treatment rather than repeating it -
  if a later lecture added nuance or corrected/extended an earlier point, reflect the most
  complete/current understanding
- Preserve any "⚠️ verify" / "[FLAG: ...]" transcription-uncertainty markers that are
  attached to specific points, so the student knows to double check those - don't
  invent new ones
- Keep Q&A content only where it adds information not already covered in the main
  material - fold a genuinely informative Q&A point into the relevant topic section
  rather than keeping a separate Q&A section
- Do not invent content that isn't present in the notes below
- Do not include a preamble, explanation, or meta-commentary about the notes themselves -
  output ONLY the final study guide markdown, starting with a level-1 heading:
  "# {class_title} - Study Guide"

Full notes to consolidate:
---
{all_notes}
---
"""


def generate_study_guide(class_code: str, class_title: str,
                          mode: str = "auto") -> tuple[bool, str | None, Path | None]:
    """Reads all of a class's accumulated per-lecture notes and asks Claude to produce
    one consolidated, topic-organized review document (notes/<CODE>_study_guide.md),
    good for exam prep - distinct from condense_session, which only cleans up ONE
    session's notes without cross-lecture synthesis. CLI/API only, same reasoning as
    condense_session: this is an even harder multi-section merge task than condensing,
    and the local GPU model's unreliability on that smaller task makes it a bad fit
    here too. Returns (True, None, path) on success, or (False, reason, None)."""
    if mode not in FORMATTING_MODES:
        raise ValueError(f"Unknown formatting mode {mode!r}, expected one of {FORMATTING_MODES}")
    if mode != "auto":
        return False, f"no LLM available in '{mode}' mode", None

    path = notes_path(class_code)
    if not path.exists():
        return False, "no notes yet for this class", None

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return False, "no notes yet for this class", None

    prompt = _build_study_guide_prompt(class_title, class_code, content)
    guide = _try_claude_cli_format(prompt) or _try_claude_api_format(prompt)
    if not guide:
        return False, "Claude CLI/API unavailable", None

    out_path = study_guide_path(class_code)
    out_path.write_text(guide.strip() + "\n", encoding="utf-8")
    return True, None, out_path


FLASHCARD_COUNT = 15


def _build_flashcards_prompt(class_title: str, class_code: str, all_notes: str, count: int) -> str:
    return f"""You are writing a {count}-question multiple-choice quiz for exam review, covering
{class_title} ({class_code}) based on the full notes below (spanning the whole semester so far).

Requirements:
- Write exactly {count} questions, spread across the different topics in the notes below
  (don't cluster them all on one topic) - weight coverage toward topics with more material
- Each question has exactly 4 answer options, only one of which is correct
- Wrong options should be plausible (real related terms/concepts a student might confuse
  the right answer with), not obviously silly - this is meant to actually test understanding
- Write a short (1-2 sentence) explanation for each question, given after the student
  answers, that states the correct answer and briefly why - written so it makes sense
  whether the student got it right or wrong
- Base questions only on material actually present in the notes below - do not invent facts
- Vary question difficulty and style (definitions, applying a concept, distinguishing
  similar terms, etc.) rather than making them all simple recall

Output ONLY a raw JSON array (no markdown code fences, no preamble/explanation), where each
element has exactly this shape:
{{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}}

"correct_index" is the 0-based index into "options" of the correct answer. Put the correct
answer in a varied/random position across questions, not always the same index.

Notes to quiz on:
---
{all_notes}
---
"""


def _parse_flashcards_json(raw: str) -> list[dict] | None:
    """Extracts and validates the JSON array from a flashcards LLM response - tolerant of
    stray markdown code fences or preamble text around the actual array, since models don't
    always follow "output ONLY json" instructions exactly. Drops individual malformed
    questions rather than failing the whole batch; returns None only if nothing usable
    survives."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None

    questions = []
    for item in parsed if isinstance(parsed, list) else []:
        if not isinstance(item, dict):
            continue
        q, options, idx, explanation = (item.get("question"), item.get("options"),
                                         item.get("correct_index"), item.get("explanation"))
        if (not isinstance(q, str) or not q.strip()
                or not isinstance(options, list) or len(options) != 4
                or not all(isinstance(o, str) and o.strip() for o in options)
                or not isinstance(idx, int) or not (0 <= idx < 4)
                or not isinstance(explanation, str)):
            continue
        questions.append({"question": q.strip(), "options": [o.strip() for o in options],
                           "correct_index": idx, "explanation": explanation.strip()})
    return questions or None


def generate_flashcards(class_code: str, class_title: str, mode: str = "auto",
                         count: int = FLASHCARD_COUNT,
                         timeout: int = CLI_TIMEOUT_SECONDS) -> tuple[bool, str | None, list[dict] | None]:
    """Generates a multiple-choice quiz from all of a class's notes so far. CLI/API only -
    same reasoning as generate_study_guide: writing plausible wrong answers and covering
    material proportionally needs real understanding of the whole notes file, not just
    single-chunk formatting. Returns (True, None, questions) on success, where each question
    is {"question", "options" (4 strings), "correct_index", "explanation"}, or
    (False, reason, None). `timeout` only needs raising for a semester's worth of notes,
    which can take the CLI longer than a single note save."""
    if mode not in FORMATTING_MODES:
        raise ValueError(f"Unknown formatting mode {mode!r}, expected one of {FORMATTING_MODES}")
    if mode != "auto":
        return False, f"no LLM available in '{mode}' mode", None

    path = notes_path(class_code)
    if not path.exists():
        return False, "no notes yet for this class", None

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return False, "no notes yet for this class", None

    prompt = _build_flashcards_prompt(class_title, class_code, content, count)
    raw = _try_claude_cli_format(prompt, timeout=timeout) or _try_claude_api_format(prompt)
    if not raw:
        return False, "Claude CLI/API unavailable", None

    questions = _parse_flashcards_json(raw)
    if not questions:
        return False, "Claude's response couldn't be parsed into quiz questions", None

    return True, None, questions


def anki_export_path(class_code: str) -> Path:
    safe = class_code.replace(" ", "_")
    return NOTES_DIR / f"{safe}_flashcards_anki.txt"


def export_flashcards_anki(class_code: str, class_title: str, questions: list[dict]) -> Path:
    """Writes a class's flashcards as a plain-text file Anki can import directly (File >
    Import), for real long-term spaced repetition - Anki's scheduler is a mature, proven
    implementation of that; nothing here tries to reimplement it.

    Deliberately recall-style, not multiple-choice: Front is just the question, Back is
    the correct answer plus its explanation - dropping the other 3 options entirely.
    Spaced-repetition research consistently favors active recall (produce the answer
    yourself) over recognition (pick it out of a list) for durable retention, and
    reviewing a card you can just pattern-match against 4 visible options would be a much
    weaker signal of whether you actually know the material. The interactive terminal
    quiz (which does use the full multiple-choice format) is a different, complementary
    exercise - this export is for ongoing review afterward, not a one-off test.

    The #directive header lines are recognized by Anki's own text importer (separator,
    notetype, deck) so the import dialog comes up pre-configured instead of needing
    manual field-mapping."""
    def _clean(text: str) -> str:
        # Tab-separated format - any literal tab/newline inside a field would corrupt
        # the column structure, so collapse them to spaces. Content is LLM-generated
        # prose and not expected to contain either, but this makes the guarantee real
        # rather than assumed.
        return " ".join(text.split())

    lines = [
        "#separator:tab",
        "#html:false",
        "#notetype:Basic",
        f"#deck:{class_title} ({class_code})",
    ]
    for q in questions:
        correct_option = q["options"][q["correct_index"]]
        front = _clean(q["question"])
        back = _clean(f"{correct_option} — {q['explanation']}")
        lines.append(f"{front}\t{back}")

    path = anki_export_path(class_code)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


CONDENSE_MIN_WORD_SHARE = 0.5   # merging duplicate autosaves never halves a real lecture's notes
CONDENSE_CHECK_MIN_WORDS = 80   # below this a short section can legitimately shrink a lot
_DAY_HEADING_RE = re.compile(r"^## +(.+?)\s*$", re.MULTILINE)


_NOTES_LINE_START = re.compile(r"^\s*(#|[-*+>|]|\d+[.)])")


def _lecture_day(content: str, session_start: int, session_part: str) -> str | None:
    """The '## <date>' heading a session's notes belong under: its own, or, for a later recording
    the same day (whose repeated heading dedupe_day_headings removed), the one above it."""
    own = _DAY_HEADING_RE.findall(session_part)
    if own:
        return own[0].strip()
    above = _DAY_HEADING_RE.findall(content[:session_start])
    return above[-1].strip() if above else None


def _condensed_problem(original: str, condensed: str, lecture_day: str | None = None) -> str | None:
    """Why a condensed section can't replace the original, or None when it can. The condense
    pass rewrites notes that already exist, so a reply that opens with a message, invents or
    loses the lecture's date heading, or drops most of the content is refused rather than
    written over them."""
    first_line = next((line for line in condensed.splitlines() if line.strip()), "")
    if not _NOTES_LINE_START.match(first_line):
        return "it starts with a message instead of notes"
    if not any(line.strip() and not line.lstrip().startswith("#") for line in condensed.splitlines()):
        return "it has no notes under its headings"
    original_days = [h.strip() for h in _DAY_HEADING_RE.findall(original)]
    condensed_days = [h.strip() for h in _DAY_HEADING_RE.findall(condensed)]
    allowed_days = set(original_days) | ({lecture_day} if lecture_day else set())
    if len(condensed_days) > 1:
        return f"it has {len(condensed_days)} date headings instead of one"
    if condensed_days and condensed_days[0] not in allowed_days:
        return f"it changed the date heading to {condensed_days[0]!r}"
    if original_days and not condensed_days:
        return "it lost the lecture's date heading"
    # Heuristic bullets are close to the raw transcript, so turning them into real notes
    # legitimately shrinks them a lot; only model-written notes are held to the word share.
    original_words = len(original.split())
    if (HEURISTIC_MARKER not in original and original_words >= CONDENSE_CHECK_MIN_WORDS
            and len(condensed.split()) < CONDENSE_MIN_WORD_SHARE * original_words):
        return f"it kept only {len(condensed.split())} of {original_words} words"
    return None


def condense_session(class_code: str, class_title: str, before_length: int,
                      mode: str = "auto", session_id: str | None = None) -> tuple[bool, str | None]:
    """Re-reviews everything written to this class's notes since `before_length`
    (the file's length when this recording session started), collapsing duplicate/
    multi-autosave sections into one clean section. Only runs in "auto" mode (CLI/API)
    - deliberately does NOT fall back to the local GPU model (gpu_formatter) the way
    format_and_save does. Testing showed the GPU model handles single-chunk formatting
    reliably but not this harder multi-section merge/dedup task: across repeated runs
    it would inconsistently drop one genuinely distinct bullet (which one varied by
    generation params) while satisfying the other instructions - a real content-loss
    risk that matters more here since condensing rewrites/replaces existing notes,
    unlike format_and_save which only appends. So "local"/"heuristic" modes are always
    a no-op for condensing for now. Returns (True, None) on success, or (False, reason)
    if there was nothing to do or the CLI/API aren't available right now."""
    if mode not in FORMATTING_MODES:
        raise ValueError(f"Unknown formatting mode {mode!r}, expected one of {FORMATTING_MODES}")
    if mode != "auto":
        return False, f"no LLM available in '{mode}' mode"

    path = notes_path(class_code)
    if not path.exists():
        return False, "no notes file yet"

    content = path.read_text(encoding="utf-8")

    # The top-level "# Class Title (CODE)" heading is written once by the very first
    # save ever made for this class and isn't part of any single lecture's content -
    # always keep it out of what gets handed to the condense pass, even when this is
    # that first-ever session (before_length == 0, so it would otherwise fall inside
    # the "session" range and the condense pass would have no reason to keep it).
    title_end = 0
    if content.startswith("# "):
        split_at = content.find("\n\n")
        if split_at != -1:
            title_end = split_at + 2
    preserve_length = max(before_length, title_end)

    if preserve_length >= len(content) and not session_id:
        return False, "nothing new to condense"

    header_part = content[:preserve_length]
    session_part = content[preserve_length:]
    session_start = preserve_length
    if session_id:
        bounds = session_bounds(content, session_id)
        if not bounds:
            return False, "session has no saved notes"
        left, right = bounds
        start_marker, end_marker = session_markers(session_id)
        session_part = content[left + len(start_marker):right - len(end_marker)]
        session_start = left
    if not session_part.strip():
        return False, "nothing new to condense"

    lecture_day = _lecture_day(content, session_start, session_part)
    prompt = _build_condense_prompt(class_title, class_code, session_part, lecture_day)
    condensed = _claude(prompt)
    if not condensed:
        return False, "Claude CLI/API unavailable"
    problem = _condensed_problem(session_part, condensed, lecture_day)
    if problem:
        return False, f"kept the notes as they were ({problem})"

    new_content = header_part.rstrip("\n") + "\n\n" + condensed.strip() + "\n"
    if session_id:
        new_content = update_session(content, session_id, condensed, replace=True)
    new_content = dedupe_day_headings(new_content)
    if path.read_text(encoding="utf-8") != content:
        return False, "notes changed during formatting; retry condensation"
    atomic_write(path, new_content, expected=content)
    return True, None
