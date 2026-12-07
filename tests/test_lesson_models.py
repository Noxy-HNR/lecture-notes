"""The Lessons page's model choice: Claude Sonnet/Opus/Haiku 5.5 through the Claude CLI, or GPT
models through the Codex CLI, each with low/medium/high effort. Fast mode is offered for the
Codex models only: a Claude lesson never runs in Claude's fast mode (it bills extra usage)."""
import json
import subprocess
from pathlib import Path

import pytest

import codex_cli
import lessons
import notes
from test_lessons import NOTES, PLAN, fakes, library  # noqa: F401  (shared fixtures)

TOPIC = "how noise-cancelling headphones work, from scratch"


@pytest.fixture(autouse=True)
def default_model():
    """configure_model changes module state for the whole process: put it back after each test."""
    yield
    lessons.configure_model(None, None, False)


@pytest.fixture
def spawned(library, monkeypatch):
    started = []
    monkeypatch.setattr(lessons, "_spawn_builder", lambda path: started.append(path) or None)
    monkeypatch.setattr(codex_cli, "available", lambda: (True, ""))
    return started


def job_of(spawned):
    return json.loads(spawned[-1].read_text(encoding="utf-8"))


# --- what a build is started with ----------------------------------------------------------------

@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5",
                                   "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"])
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_every_model_takes_every_effort(spawned, model, effort):
    lessons.start_lesson({"topic": TOPIC, "model": model, "effort": effort, "fast": True})
    job = job_of(spawned)
    fast_allowed = model.startswith("gpt-")
    assert (job["model"], job["effort"], job["fast"]) == (model, effort, fast_allowed)
    spawned[-1].unlink()


def test_unknown_choices_fall_back_to_sonnet_high_and_fast_off(spawned):
    lessons.start_lesson({"topic": TOPIC, "model": "gpt-99", "effort": "xhigh", "fast": "yes"})
    job = job_of(spawned)
    assert (job["model"], job["effort"], job["fast"]) == ("claude-sonnet-5-5", "high", False)


def test_an_older_page_without_model_choice_still_builds_with_its_claude_effort(spawned):
    lessons.start_lesson({"topic": TOPIC, "claude_effort": "medium"})
    job = job_of(spawned)
    assert (job["model"], job["effort"], job["fast"]) == ("claude-sonnet-5-5", "medium", False)


def test_a_codex_model_without_codex_installed_is_refused_before_any_job(library, monkeypatch):
    monkeypatch.setattr(lessons, "_spawn_builder", lambda path: pytest.fail("no job should start"))
    monkeypatch.setattr(codex_cli, "available", lambda: (False, "the Codex CLI isn't installed"))
    with pytest.raises(ValueError, match="GPT-6 Luna needs the Codex CLI isn't installed"):
        lessons.start_lesson({"topic": TOPIC, "model": "gpt-6-luna"})


# --- where each call goes ------------------------------------------------------------------------------

def test_claude_choice_sets_model_and_effort_and_never_fast_mode(monkeypatch):
    lessons.configure_model("claude-opus-5-5", "low", True)   # an old page could still send fast
    seen = {}

    def run(args, **kwargs):
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0, "## Lesson\n\nwritten", "")
    monkeypatch.setattr(notes, "_find_claude_cli", lambda: "claude")
    monkeypatch.setattr(notes.subprocess, "run", run)
    assert lessons._ask_model("prompt", 60) == "## Lesson\n\nwritten"
    args = seen["args"]
    assert args[args.index("--model") + 1] == "claude-opus-5-5"
    assert args[args.index("--effort") + 1] == "low"
    assert "--settings" not in args and "fastMode" not in " ".join(args)
    assert lessons.lesson_fast is False and notes.claude_fast is False


def test_claude_without_fast_mode_passes_no_settings(monkeypatch):
    lessons.configure_model("claude-haiku-5-5", "medium", False)
    seen = {}
    monkeypatch.setattr(notes, "_find_claude_cli", lambda: "claude")
    monkeypatch.setattr(notes.subprocess, "run", lambda args, **k: seen.update(args=args) or
                        subprocess.CompletedProcess(args, 0, "## Lesson\n\nok", ""))
    lessons._ask_model("prompt", 60)
    assert "--settings" not in seen["args"] and seen["args"][seen["args"].index("--model") + 1] == "claude-haiku-5-5"


def test_note_saves_are_untouched_by_a_lesson_choice():
    """A lesson build configures its own process only; the recorder's note saves never change."""
    lessons.configure_model(None, None, False)
    assert notes.claude_model == notes.CLAUDE_MODEL == "claude-sonnet-5-5"
    assert notes.claude_effort == "high" and notes.claude_fast is False


def test_codex_choice_goes_to_codex_with_its_settings(monkeypatch):
    lessons.configure_model("gpt-6.2-sol", "medium", True)
    calls = []
    monkeypatch.setattr(codex_cli, "run", lambda prompt, model, effort, fast, timeout, web_search=False:
                        calls.append((model, effort, fast, web_search)) or '{"ok": true}')
    monkeypatch.setattr(notes, "_try_claude_cli_format", lambda *a, **k: pytest.fail("Claude was called"))
    assert lessons._ask_model("prompt", 60) == '{"ok": true}'
    lessons._ask_model("find videos", 60, web_search=True)
    assert calls == [("gpt-6.2-sol", "medium", True, False), ("gpt-6.2-sol", "medium", True, True)]
    assert notes.claude_fast is False, "Claude's fast mode is only for Claude models"


def test_codex_failure_explains_itself(monkeypatch):
    lessons.configure_model("gpt-6-luna", "low", False)
    monkeypatch.setattr(codex_cli, "last_failure", "GPT-6 Luna (Codex) exited with code 1: not signed in")
    assert lessons._plan_failure_message() == \
        "The lesson could not be written: GPT-6 Luna (Codex) exited with code 1: not signed in."


# --- usage-limit fallback between the two subscriptions --------------------------------------------------

CLAUDE_LIMIT = "the Claude CLI exited with code 1: You've hit your limit · resets 3pm (America/Chicago)"
CODEX_LIMIT = "GPT-6.2 Astra (Codex) exited with code 1: ERROR: You've hit your usage limit. Try again at 3:52 PM."


@pytest.fixture
def both_installed(monkeypatch):
    monkeypatch.setattr(codex_cli, "available", lambda: (True, ""))
    monkeypatch.setattr(notes, "cli_available", lambda: True)
    monkeypatch.setattr(notes, "_try_claude_api_format", lambda *a, **k: pytest.fail("the paid API was called"))


def claude_out_of_usage(monkeypatch, calls):
    def cli(prompt, timeout=None, web_search=False):
        calls.append(("claude", notes.claude_model))
        notes.last_cli_failure = CLAUDE_LIMIT
        return None
    monkeypatch.setattr(notes, "_try_claude_cli_format", cli)


def test_claude_usage_limit_moves_the_rest_of_the_build_to_codex(monkeypatch, both_installed):
    lessons.configure_model("claude-sonnet-5-5", "medium", False)
    calls = []
    claude_out_of_usage(monkeypatch, calls)
    monkeypatch.setattr(codex_cli, "run", lambda prompt, model, effort, fast, timeout, web_search=False:
                        calls.append(("codex", model, effort, fast, web_search)) or "reply")
    assert lessons._ask_model("plan", 60) == "reply"
    assert lessons._ask_model("find videos", 60, web_search=True) == "reply"
    assert calls == [("claude", "claude-sonnet-5-5"), ("codex", "gpt-6.2-astra", "medium", False, False),
                     ("codex", "gpt-6.2-astra", "medium", False, True)], "Claude is asked once, then left alone"
    assert lessons.lesson_model == "gpt-6.2-astra" and lessons.chosen_model == "claude-sonnet-5-5"
    assert "Claude's usage limit was reached, so GPT-6.2 Astra wrote" in lessons.fallback_note


def test_codex_usage_limit_moves_to_claude_with_fast_mode_off(monkeypatch, both_installed):
    lessons.configure_model("gpt-6.2-sol", "low", True)
    calls = []

    def codex(prompt, model, effort, fast, timeout, web_search=False):
        calls.append(("codex", model))
        codex_cli.last_failure = CODEX_LIMIT
        return None
    monkeypatch.setattr(codex_cli, "run", codex)
    monkeypatch.setattr(notes, "_try_claude_cli_format", lambda prompt, timeout=None, web_search=False:
                        calls.append(("claude", notes.claude_model, notes.claude_effort, notes.claude_fast)) or "ok")
    assert lessons._ask_model("plan", 60) == "ok"
    assert calls == [("codex", "gpt-6.2-sol"), ("claude", "claude-opus-5-5", "low", False)]
    assert lessons.lesson_fast is False
    assert lessons.fallback_note.startswith("Codex's usage limit was reached, so Claude Opus 5.5")


@pytest.mark.parametrize("failure", ["the Claude CLI exited with code 1: not signed in",
                                     "the Claude CLI did not finish within 15 minutes",
                                     "the Claude CLI exited with code 1: API Error: 429 rate limit, retry"])
def test_other_failures_do_not_switch(monkeypatch, both_installed, failure):
    lessons.configure_model("claude-sonnet-5-5", "high", False)
    monkeypatch.setattr(lessons.notes, "_try_claude_api_format", lambda *a, **k: None)
    monkeypatch.setattr(notes, "_try_claude_cli_format",
                        lambda *a, **k: setattr(notes, "last_cli_failure", failure))
    monkeypatch.setattr(codex_cli, "run", lambda *a, **k: pytest.fail("Codex was called"))
    assert lessons._ask_model("plan", 60) is None
    assert lessons.lesson_model == "claude-sonnet-5-5" and lessons.fallback_note is None


def test_no_switch_when_the_other_cli_is_not_installed(monkeypatch, both_installed):
    lessons.configure_model("claude-haiku-5-5", "high", False)
    monkeypatch.setattr(codex_cli, "available", lambda: (False, "not installed"))
    monkeypatch.setattr(codex_cli, "run", lambda *a, **k: pytest.fail("Codex was called"))
    claude_out_of_usage(monkeypatch, [])
    api = []
    monkeypatch.setattr(notes, "_try_claude_api_format", lambda prompt, max_tokens=0: api.append(1) or "api")
    assert lessons._ask_model("plan", 60) == "api", "the existing API-key fallback still applies"
    assert lessons.lesson_model == "claude-haiku-5-5" and lessons.fallback_note is None


def test_when_both_are_out_the_error_names_both(monkeypatch, both_installed):
    lessons.configure_model("claude-sonnet-5-5", "high", False)
    claude_out_of_usage(monkeypatch, [])
    monkeypatch.setattr(notes, "_try_claude_api_format", lambda *a, **k: None)

    def codex(*a, **k):
        codex_cli.last_failure = CODEX_LIMIT
    monkeypatch.setattr(codex_cli, "run", codex)
    assert lessons._ask_model("plan", 60) is None
    message = lessons._plan_failure_message()
    assert message.startswith(f"The lesson could not be written: {CLAUDE_LIMIT}; the fallback to GPT-6.2 Astra failed")
    assert "hit your usage limit" in message


@pytest.mark.parametrize("failure", [CLAUDE_LIMIT, CODEX_LIMIT,
                                     "the Claude CLI exited with code 1: You've hit your 5-hour limit · resets 11:50am",
                                     "the Claude CLI exited with code 1: You've hit your weekly limit",
                                     "the Claude CLI exited with code 1: Claude AI usage limit reached|1764961200"])
def test_real_limit_wordings_are_recognised(failure):
    assert lessons.is_usage_limit(failure)


@pytest.mark.parametrize("returncode", [1, 0])
def test_codex_keeps_a_limit_line_buried_in_stderr(monkeypatch, returncode):
    noisy = ("OpenAI Codex v0.167.0\n--------\nworkdir: x\nmodel: gpt-6.2-astra\n"
             "ERROR: You've hit your usage limit. Upgrade to Pro or try again at 3:52 PM.\n"
             "tokens used: 0\nsession closed\nbye\n")

    class Limited:
        def __init__(self, args, **kwargs):
            self.returncode = returncode

        def communicate(self, text, timeout=None):
            return "", noisy
    monkeypatch.setattr(codex_cli, "find_cli", lambda: ["node", "codex.js"])
    monkeypatch.setattr(codex_cli.subprocess, "Popen", Limited)
    assert codex_cli.run("p", "gpt-6.2-astra") is None
    assert lessons.is_usage_limit(codex_cli.last_failure), codex_cli.last_failure


def test_claude_keeps_a_limit_line_on_stdout_when_stderr_has_other_text(monkeypatch):
    monkeypatch.setattr(notes, "_find_claude_cli", lambda: "claude")
    monkeypatch.setattr(notes.subprocess, "run", lambda args, **k: subprocess.CompletedProcess(
        args, 1, "You've hit your 5-hour limit · resets 11:50am\n", "(node:1) DeprecationWarning: something\n"))
    assert notes._try_claude_cli_format("p") is None
    assert lessons.is_usage_limit(notes.last_cli_failure), notes.last_cli_failure
    assert "resets 11:50am" in notes.last_cli_failure, "the cleanup reads the reset time from it"


def test_every_model_has_a_fallback_on_the_other_subscription():
    for model in [*notes.CLAUDE_MODELS, *codex_cli.MODELS]:
        target = lessons.FALLBACK_MODELS[model]
        assert (model in codex_cli.MODELS) != (target in codex_cli.MODELS)
        assert target in notes.CLAUDE_MODELS or target in codex_cli.MODELS


def test_a_built_lesson_records_the_switch(library, monkeypatch, both_installed):
    lessons.configure_model("claude-sonnet-5-5", "high", False)
    claude_out_of_usage(monkeypatch, [])
    monkeypatch.setattr(codex_cli, "run", lambda *a, **k: json.dumps(PLAN))
    monkeypatch.setattr(lessons, "image_candidates", lambda visual: [])
    monkeypatch.setattr(lessons.speech, "available", lambda: (True, ""))
    monkeypatch.setattr(lessons.speech, "synthesize", lambda text, path, voice=None, speed=1.0:
                        path.write_bytes(b"OggS") or 10.0)
    job = {}
    lesson_id = lessons.build_lesson("CHEM 1450", lessons.date(2026, 9, 2), lessons.date(2026, 9, 9),
                                     lessons.speech.DEFAULT_VOICE, job)
    record = lessons.get_lesson(lesson_id)
    assert record["model"] == "gpt-6.2-astra" and record["chosen_model"] == "claude-sonnet-5-5"
    assert record["warnings"][0].startswith("Claude's usage limit was reached")
    assert job["fallback"] == record["warnings"][0] and job["model_now"] == "gpt-6.2-astra"


# --- the Codex command line ----------------------------------------------------------------------------

def test_codex_command_is_read_only_ephemeral_and_strict():
    args = codex_cli.command("C:/tmp/w", "gpt-6.1-terra", "low", True, False, "C:/tmp/w/reply.txt")
    assert args[args.index("-m") + 1] == "gpt-6.1-terra"
    joined = " ".join(args)
    for flag in ("exec", "--strict-config", "--ignore-user-config", "--ephemeral", "-s read-only",
                 'model_reasoning_effort="low"', 'web_search="disabled"', 'service_tier="fast"',
                 "-o C:/tmp/w/reply.txt"):
        assert flag in joined
    assert args[-1] == "-", "the prompt goes in on stdin, never on the command line"
    plain = " ".join(codex_cli.command("w", "gpt-6-luna", "high", False, True, "r"))
    assert "service_tier" not in plain and 'web_search="live"' in plain


def test_codex_run_reads_the_reply_file(monkeypatch):
    class FakeProcess:
        returncode = 0

        def __init__(self, args, **kwargs):
            self.args = args
            Path(args[args.index("-o") + 1]).write_text("  the reply  ", encoding="utf-8")

        def communicate(self, text, timeout=None):
            assert text.startswith("You are being used as a plain text generator") and text.endswith("PROMPT")
            return "", ""
    monkeypatch.setattr(codex_cli, "find_cli", lambda: ["node", "codex.js"])
    monkeypatch.setattr(codex_cli.subprocess, "Popen", FakeProcess)
    assert codex_cli.run("PROMPT", "gpt-6-luna", "low") == "the reply"


def test_codex_run_reports_a_failure(monkeypatch):
    class Failing:
        returncode = 1

        def __init__(self, args, **kwargs):
            pass

        def communicate(self, text, timeout=None):
            return "", "error: you are not signed in\n"
    monkeypatch.setattr(codex_cli, "find_cli", lambda: ["node", "codex.js"])
    monkeypatch.setattr(codex_cli.subprocess, "Popen", Failing)
    assert codex_cli.run("p", "gpt-6-luna") is None
    assert codex_cli.last_failure == "GPT-6 Luna (Codex) exited with code 1: error: you are not signed in"


def test_codex_refuses_a_model_it_does_not_offer():
    assert codex_cli.run("p", "gpt-5.6-sol") is None and "isn't one of the Codex models" in codex_cli.last_failure


def test_the_page_gets_the_model_list(monkeypatch):
    monkeypatch.setattr(codex_cli, "available", lambda: (True, ""))
    monkeypatch.setattr(notes, "cli_available", lambda: True)
    options = lessons.model_options()
    assert [o["id"] for o in options] == ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5",
                                          "gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"]
    assert {o["provider"] for o in options} == {"claude", "codex"} and all(o["available"] for o in options)


# --- study material from review sessions ---------------------------------------------------------------

def test_study_material_goes_into_the_prompt_and_the_plan_key(library):
    material = "## Kahoot: Exam 6 review\n1. What does ploidy tell us?\n   ANSWER: sets of chromosomes"
    prompt = lessons.build_lesson_prompt("Chem", "CHEM 1450", "2026-09-02", "2026-09-09", "notes", "", 0, material)
    assert "EXAM-STYLE STUDY MATERIAL" in prompt and "What does ploidy tell us?\n   ANSWER" in prompt
    assert prompt.index("STUDY MATERIAL:") < prompt.index("NOTES (")
    plain = lessons.build_lesson_prompt("Chem", "CHEM 1450", "2026-09-02", "2026-09-09", "notes")
    assert "STUDY MATERIAL" not in plain
    start, end = lessons.date(2026, 9, 2), lessons.date(2026, 9, 9)
    assert lessons.plan_cache_path("CHEM 1450", start, end, "notes") == \
        lessons.plan_cache_path("CHEM 1450", start, end, "notes", "", 0, ""), "plain builds keep their keys"
    assert lessons.plan_cache_path("CHEM 1450", start, end, "notes", "", 0, material) != \
        lessons.plan_cache_path("CHEM 1450", start, end, "notes")


def test_study_material_is_kept_line_by_line_and_limited():
    assert lessons.clean_materials("a\r\nb\x00c\n\n") == "a\nb c"
    assert lessons.clean_materials(None) == ""
    with pytest.raises(ValueError):
        lessons.clean_materials("x" * (lessons.MAX_MATERIALS_CHARS + 1))


def test_a_build_carries_its_study_material_to_the_builder(spawned):
    lessons.start_lesson({"class_code": "CHEM 1450", "start": "2026-09-02", "end": "2026-09-09",
                          "materials": "Q: Hydroxyl?\nA: -OH"})
    assert job_of(spawned)["materials"] == "Q: Hydroxyl?\nA: -OH"


def test_a_built_lesson_used_the_study_material(library, fakes):
    fakes.replies = [json.dumps(PLAN)]
    lesson_id = lessons.build_lesson("CHEM 1450", lessons.date(2026, 9, 2), lessons.date(2026, 9, 9),
                                     lessons.speech.DEFAULT_VOICE, {}, materials="Q: Carbonyl?\nA: C=O")
    assert "Q: Carbonyl?\nA: C=O" in fakes.prompts[0]
    assert lessons.get_lesson(lesson_id)["study_material_chars"] == len("Q: Carbonyl?\nA: C=O")
