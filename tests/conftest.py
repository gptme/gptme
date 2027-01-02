"""Test configuration and shared fixtures."""

import copy
import http.server
import json
import logging
import os
import queue
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import kill_guard
import pytest
import requests
import slow_budget

# Hook implementation lives in its own module so the regression test can load
# the exact shipped code via `-p retry_compat` instead of a copy.
from retry_compat import pytest_runtest_teardown  # noqa: F401
from thread_leak import (
    diff_threads,
    format_leaks,
    format_thread_stacks,
    is_dict_iteration_race,
    snapshot_threads,
)

import gptme.init as _gptme_init
from gptme.config import get_config, set_config
from gptme.init import init
from gptme.llm.retry_abort import interrupt_thread
from gptme.tools import clear_tools
from gptme.tools import shell as shell_module
from gptme.tools.rag import _has_gptme_rag
from gptme.tools.subagent import (
    _completion_queue,
    _progress_queue,
    _shadowed_subagents,
    _subagent_results,
    _subagent_results_lock,
    _subagents,
    _subagents_lock,
)
from gptme.tools.subagent.concurrency import _reset_slot_sem

logger = logging.getLogger(__name__)

# From here on no test can signal a process that this test run didn't start.
kill_guard.install()

# ``shutdown()`` waits until ``serve_forever`` looks for it, by default every half
# second. Tests start and stop hundreds of local servers.
socketserver.BaseServer.serve_forever.__defaults__ = (0.02,)

# Set at session start if Anthropic API quota is exhausted or API key is invalid
_anthropic_quota_exhausted = False
# Human-readable reason for why requires_api tests are being skipped
_anthropic_skip_reason = "Anthropic API quota exhausted or invalid API key"

# Error patterns that indicate Anthropic API quota/rate-limit exhaustion.
# Keep these Anthropic-specific to avoid silently masking failures from other providers.
_QUOTA_ERROR_PATTERNS = [
    "usage limits",
    "rate limit",
    "quota exceeded",
    "billing hard limit",
    "insufficient_quota",
    "exceeded your current quota",
    "spending limit",
    # Anthropic-specific authentication failures — treat as "can't run API tests"
    "authentication_error",
    "invalid x-api-key",
]


def _check_supports_symlinks() -> bool:
    """Check if the filesystem and environment support creating symlinks."""
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "target"
        target.touch()
        link = Path(td) / "link"
        try:
            link.symlink_to(target)
            return True
        except (OSError, NotImplementedError):
            return False


SUPPORTS_SYMLINKS = _check_supports_symlinks()


@pytest.fixture
def requires_symlinks():
    """Fixture that skips a test if symlinks are not supported or permitted in this environment."""
    if not SUPPORTS_SYMLINKS:
        pytest.skip("Symlinks not supported or permitted in this environment")


def has_api_key() -> bool:
    """Check process credentials, not the user config isolated by test fixtures."""
    return any(
        os.environ.get(key) or os.environ.get(f"GPTME_{key}")
        for key in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "DEEPSEEK_API_KEY",
        )
    )


def _check_anthropic_quota_exhausted() -> bool:
    """Make a minimal API call to detect if Anthropic API tests should be skipped.

    Returns True if quota is exhausted or the API key is invalid/missing,
    False if the API is available or ANTHROPIC_API_KEY is not configured.
    Runs whenever ANTHROPIC_API_KEY is configured, unless MODEL names another
    provider: a key that MODEL never uses must not skip that model's tests.
    """
    model = os.environ.get("MODEL", "")
    if model:
        provider = model.split("/", 1)[0]
        if "/" not in model:
            from gptme.llm.models import get_model

            try:
                provider = get_model(model).provider
            except ValueError:
                # An invalid selection must fail its own tests, not skip them
                # because of a key it may never use.
                return False
        if provider != "anthropic":
            return False
    api_key = os.environ.get("GPTME_ANTHROPIC_API_KEY") or os.environ.get(
        "ANTHROPIC_API_KEY", ""
    )
    if not api_key:
        return False
    try:
        import anthropic
    except ImportError:
        return False
    try:
        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
        )
        return False
    except anthropic.BadRequestError as e:
        error_str = str(e).lower()
        if any(p in error_str for p in _QUOTA_ERROR_PATTERNS):
            logger.warning(f"Anthropic API quota exhausted: {e}")
            return True
        return False
    except anthropic.RateLimitError as e:
        logger.warning(f"Anthropic API rate limited: {e}")
        return True
    except anthropic.AuthenticationError as e:
        logger.warning(
            f"Anthropic API key invalid — requires_api tests will be skipped: {e}"
        )
        return True
    except Exception:
        return False


def pytest_addoption(parser):
    parser.addoption(
        "--snapshot-update",
        action="store_true",
        default=False,
        help="Regenerate visual snapshot baselines instead of comparing against them.",
    )


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "requires_api: mark test as requiring an API key",
    )
    # Lists unmarked slow tests when GPTME_UNMARKED_SLOW_SECONDS is set (#5622).
    if not config.pluginmanager.is_registered(slow_budget):
        config.pluginmanager.register(slow_budget, "slow_budget")
    # Disable pre-commit checks during tests to avoid interference
    os.environ["GPTME_CHECK"] = "false"
    # Disable chat history context during tests for predictable prompts
    os.environ["GPTME_CHAT_HISTORY"] = "false"
    # Conversations the suite starts (also in subprocesses) are not work
    os.environ["GPTME_RUN_KIND"] = "test"
    # A developer's own setting: it would report the suite's runs, and adds
    # 1.5 seconds to each gptme process that a test starts
    os.environ.pop("GPTME_TELEMETRY_ENABLED", None)


def pytest_exception_interact(node, call, report):
    """Dump every live thread's stack when the dict-iteration race fires.

    CI only ever showed a single truncated frame for this failure
    (``contextlib.py:135`` in ``_GeneratorContextManager.__enter__``), naming
    neither the generator that was iterating nor the thread that mutated the
    dict underneath it. Without the thread stacks the class is undiagnosable,
    which is why five instance-level fixes chased the crash site instead of the
    leaker. Print them at the moment of failure.
    """
    if not is_dict_iteration_race(
        getattr(call, "excinfo", None) and call.excinfo.value
    ):
        return
    print(
        f"\n=== dict-iteration race in {node.nodeid} ({report.when}) ===\n"
        f"{format_thread_stacks()}\n"
        "=== end thread dump ===",
        file=sys.stderr,
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Convert API quota/rate-limit failures to skips for requires_api tests.
    Also suppresses pytest-retry StashKey teardown errors.

    The session-start quota check may pass with a tiny haiku call, but the
    actual test can hit quota limits with heavier models or longer generations.
    This hook catches those mid-run failures and converts them to skips.

    For the StashKey case: when pytest-retry retries a test that uses tmp_path,
    pytest's stash-based fixture tracking loses its key during teardown of the
    retried attempt (an architectural issue in pytest-retry, not version-specific).
    The test body itself passed; treat the teardown as passed to prevent a
    spurious CI ERROR from masking the real result.
    """
    report = yield

    if (
        report.when == "call"
        and report.failed
        and "requires_api" in item.keywords
        and call.excinfo is not None
    ):
        error_str = str(call.excinfo.value).lower()
        if any(pattern in error_str for pattern in _QUOTA_ERROR_PATTERNS):
            report.outcome = "skipped"
            report.longrepr = f"API quota exhausted or invalid credentials during test: {call.excinfo.value}"

    # Count call-phase attempts so the teardown guard below can verify the test
    # was actually retried (not just that a single passing call existed). Track
    # whether the last call passed so we know the retry succeeded.
    if report.when == "call":
        item._stash_guard_call_attempts = (
            getattr(item, "_stash_guard_call_attempts", 0) + 1
        )
        item._stash_guard_call_passed = report.passed

    # pytest-retry compat: tmp_path (and caplog) stash keys are
    # populated by pytest's fixture machinery during the first (failed) attempt.
    # When pytest-retry re-runs the test body without a full fixture re-setup,
    # the stash entry is absent during teardown of the retried (passing) attempt,
    # producing KeyError: <_pytest.stash.StashKey object at 0x...>.
    # Three-way guard to avoid masking genuine teardown failures (Greptile P1):
    #   (a) test was actually retried (>1 call attempts seen by this hook)
    #   (b) the last call attempt passed (retry succeeded)
    #   (c) the error is specifically from _pytest.stash internals
    if (
        report.when == "teardown"
        and getattr(item, "_stash_guard_call_attempts", 0) > 1
        and getattr(item, "_stash_guard_call_passed", False)
    ):
        longrepr_str = str(report.longrepr)
        if "_pytest.stash.StashKey" in longrepr_str and "KeyError" in longrepr_str:
            logger.warning(
                "Suppressed pytest-retry StashKey teardown error (known "
                "infrastructure artifact, not version-specific) "
                "for %s — the test body passed; this is a known infrastructure "
                "artifact (see ErikBjare/bob#1084)",
                item.nodeid,
            )
            report.outcome = "passed"
            report.longrepr = None

    return report


def pytest_collection_modifyitems(config, items):
    """Skip tests marked as requiring API key if no key is configured or quota exhausted."""
    if not has_api_key():
        # Set environment variables to override LLM provider config
        os.environ["MODEL"] = "local/test"
        os.environ["OPENAI_BASE_URL"] = "http://localhost:666"

        skip_api = pytest.mark.skip(reason="No API key configured")
        for item in items:
            if "requires_api" in item.keywords:
                item.add_marker(skip_api)
    elif _anthropic_quota_exhausted:
        skip_api = pytest.mark.skip(reason=_anthropic_skip_reason)
        for item in items:
            if "requires_api" in item.keywords:
                item.add_marker(skip_api)

    # Wire up no_retry: prevent pytest-retry from retrying these tests.
    # flaky(retries=0) is NOT sufficient — the retry loop always runs at least once.
    # condition=False causes pytest-retry to return early before any retry attempt.
    # append=False prepends our marker so get_closest_marker() finds it first,
    # even if pytest-retry already added flaky(retries=N) during its own
    # pytest_collection_modifyitems pass.
    no_retry_mark = pytest.mark.flaky(condition=False)
    for item in items:
        if "no_retry" in item.keywords:
            item.add_marker(no_retry_mark, append=False)


def pytest_sessionstart(session):
    global _anthropic_quota_exhausted
    # Download the embedding model before running tests.
    download_model()
    # Check if Anthropic quota is exhausted to skip API tests gracefully.
    if has_api_key():
        _anthropic_quota_exhausted = _check_anthropic_quota_exhausted()
        if _anthropic_quota_exhausted:
            logger.warning(
                "⚠️  Anthropic API quota exhausted — requires_api tests will be skipped"
            )


def download_model():
    if not _has_gptme_rag():
        return

    try:
        # downloads the model if it doesn't exist
        from chromadb.utils import embedding_functions  # fmt: skip
    except ImportError:
        return

    # DefaultEmbeddingFunction downloads the model lazily on first use;
    # trigger a dummy embedding to pre-cache it before tests run
    ef = embedding_functions.DefaultEmbeddingFunction()
    if ef:
        try:
            ef(["test"])
        except Exception:
            # Ignore errors; model will be downloaded on actual test use
            pass


@pytest.fixture
def manual_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the server ask about every tool, including read-only ones."""
    monkeypatch.setenv("GPTME_TOOL_AUTO_APPROVE", "off")


@pytest.fixture
def no_step_startup_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer step requests at once instead of waiting 5 s for a first token.

    For tests whose step never sends one, usually because they replace the step
    thread with a mock. Don't use it where the test expects an early error in
    the response. One look at the events remains, so an error that was already
    sent is still returned.
    """
    pytest.importorskip("flask")
    monkeypatch.setattr("gptme.server.api_v2_sessions._STEP_STARTUP_TIMEOUT", 0.05)


@pytest.fixture
def git_signing_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every git commit and tag in the test unsigned.

    Code under test may commit with only its own ``-c`` flags, and then inherits
    the developer's ``commit.gpgsign``. Git reads ``GIT_CONFIG_COUNT`` entries
    like ``-c``, above the global and repository config, so this wins over both
    without changing what the code itself asks for (gptme/gptme#8188). Entries
    already in the environment (a container's ``safe.directory``) are kept.
    """
    base = int(os.environ.get("GIT_CONFIG_COUNT") or 0)
    pairs = [("commit.gpgsign", "false"), ("tag.gpgsign", "false")]
    for i, (key, value) in enumerate(pairs, start=base):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{i}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{i}", value)
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(base + len(pairs)))


@pytest.fixture
def auth_headers():
    """Provide authentication headers for HTTP requests to test server."""
    return {"Authorization": "Bearer test-token-for-server-thread"}


@pytest.fixture(scope="session", autouse=True)
def isolated_ipython_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Give IPython shells a per-worker profile dir instead of ``~/.ipython``.

    Otherwise every xdist worker (and the developer's own IPython) shares one
    ``history.sqlite``; a busy machine then sees it locked and a test fails
    while IPython cleans up.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("IPYTHONDIR", str(tmp_path_factory.mktemp("ipython")))
        yield


@pytest.fixture(autouse=True)
def restore_cwd():
    """Restore the process cwd after every test.

    Several code paths still do a process-wide ``os.chdir()`` with no matching
    restore (e.g. CLI ``chat()`` and thread-mode subagents). Under pytest-xdist
    a leaked cwd survives to the next test on the same worker, making an
    unrelated test like ``test_shell_cd_chdir`` fail deterministically depending
    on run order (gptme/gptme#3850). Defined first among the autouse fixtures
    so its teardown runs last, undoing a chdir made during another fixture's
    teardown too.
    """
    original_cwd = os.getcwd()
    yield
    os.chdir(original_cwd)


def _is_pytest_log_handler(handler: logging.Handler) -> bool:
    # pytest attaches and detaches its own capture handlers around each phase.
    return type(handler).__module__ == "_pytest.logging"


@pytest.fixture(autouse=True)
def restore_root_log_handlers() -> Iterator[None]:
    """Undo root-logger handler changes a test leaves behind.

    CLI tests that run ``gptme.cli.main`` call ``init_logging``, which installs
    a Rich handler on the root logger with ``basicConfig(force=True)``. In
    interactive mode that handler writes to the shared Rich console, which
    resolves ``sys.stdout`` at emit time. Left installed, it sends every later
    warning on the same xdist worker to whatever stdout is current, so a
    later ``CliRunner`` test that asserts clean JSONL stdout fails depending on
    run order. Restore the non-pytest handlers to the pre-test set and the root
    level that ``basicConfig(level=...)`` changes; pytest's own capture handlers
    are managed by pytest and left alone.
    """
    root = logging.getLogger()
    before = [h for h in root.handlers if not _is_pytest_log_handler(h)]
    level = root.level
    yield
    root.setLevel(level)
    for handler in list(root.handlers):
        if not _is_pytest_log_handler(handler) and handler not in before:
            root.removeHandler(handler)
    for handler in before:
        if handler not in root.handlers:
            root.addHandler(handler)


@pytest.fixture(autouse=True)
def letters_answer_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Don't wait in TUI dialogs for a letter to turn out to be a message.

    ``test_tui_dialog_first_letter.py`` tests that wait. This doesn't import the
    TUI for tests without one: a test that imports it itself and presses letters
    in a dialog has to set the delay there.
    """
    if tui := sys.modules.get("gptme.tui.app"):
        monkeypatch.setattr(tui.DialogScreen, "ANSWER_DELAY", 0)


@pytest.fixture(autouse=True)
def fresh_rich_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let each test create rich's global console itself.

    ``rich.print`` keeps one console per process and decides about colours when
    it is created. A test that printed first with colours on left them on for
    every later test on the same xdist worker, so assertions on plain output
    failed depending on run order.
    """
    monkeypatch.setattr("rich._console", None)


@pytest.fixture(autouse=True)
def clear_session_deadline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the host's session-deadline configuration out of every test.

    Runners that enforce a wall-clock limit export ``GPTME_SESSION_START`` and
    ``GPTME_SESSION_DEADLINE`` (gptme/gptme#4890). When the suite itself runs
    inside such a session, the time-awareness hook switches to deadline mode
    and elapsed-time assertions fail, or a test gets an unexpected deadline
    notice once the host session passes 70% of its budget. Tests that exercise
    deadline mode set these variables explicitly with ``monkeypatch.setenv``.
    """
    from gptme.hooks.time_awareness import DEADLINE_ENV_VARS

    for name in DEADLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def clear_lesson_dropout_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the host's randomized lesson-dropout rate out of every test.

    Agent hosts that measure lesson effects export ``LESSON_DROPOUT_EPSILON``
    (and ``LESSON_DROPOUT_EPSILON_VALIDATED_CORE``). Inherited by the suite,
    ``auto_include_lessons`` withholds a random share of matched lessons, so
    tests that count included lessons fail intermittently. Tests that exercise
    dropout set these variables explicitly with ``monkeypatch.setenv``.
    """
    for name in ("LESSON_DROPOUT_EPSILON", "LESSON_DROPOUT_EPSILON_VALIDATED_CORE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def reset_session_allow_hosts() -> Iterator[None]:
    """Clear the web-tool host allowlist around every test.

    ``set_session_allow_hosts`` writes a module-level ``ContextVar`` that
    outlives the test that set it on the same xdist worker. A test that installs
    an explicit allowlist — e.g. the empty ``[]`` in ``test_url_safety.py``,
    which means "block every host" — otherwise leaks it to every later test on
    that worker, so an unrelated browser test fails deterministically depending
    on run order with ``Host 'example.com' is not in the session's
    allowed-hosts list ()``. Reset to ``None`` (unrestricted, the default)
    before and after each test so no test can observe or leave a stale list.

    ``tests/test_session_allowlist_isolation.py`` drives this fixture's own
    generator directly, so the guard fails if the reset wiring is ever removed.
    """
    from gptme.tools._url_safety import set_session_allow_hosts

    set_session_allow_hosts(None)
    yield
    set_session_allow_hosts(None)


@pytest.fixture(autouse=True)
def no_provider_web_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the host's provider keys out of the browser tool's search engines.

    With an Anthropic, OpenAI or Gemini key in the environment, search() would
    list (and call) that provider's web search. Tests that exercise it patch
    ``_browser_keysearch`` themselves.
    """
    monkeypatch.setattr(
        "gptme.tools._browser_keysearch.available_key_engines", lambda: []
    )


#: nodeid -> leaked thread names, collected across the session for the summary.
_thread_leaks: dict[str, list[str]] = {}


@pytest.fixture(autouse=True)
def detect_leaked_threads(request):
    """Name any thread a test leaves running past teardown.

    A leaked thread that later lazy-imports mutates ``sys.modules`` while an
    unrelated test's main thread iterates it, producing ``RuntimeError:
    dictionary changed size during iteration`` in a file that has no threads of
    its own. #3257 fixed this for registered *subagent* threads; gptme starts
    threads from ~27 other sites (server, ACP, computer transport, shell, hooks,
    oauth, sound, tokens), so the class needs a generic detector.

    Defined first among the autouse fixtures so its teardown runs *last* —
    after ``cleanup_subagents_after`` has had its chance to join.

    Reports only by default. Set ``GPTME_STRICT_THREAD_LEAKS=1`` to fail the
    offending test instead, which is how a specific leaker gets pinned down
    once the summary points at it.
    """
    before = snapshot_threads()
    yield
    leaks = diff_threads(before)
    if not leaks:
        return
    nodeid = request.node.nodeid
    _thread_leaks[nodeid] = [leak.name for leak in leaks]
    report = format_leaks(nodeid, leaks)
    logger.warning("%s", report)
    if os.environ.get("GPTME_STRICT_THREAD_LEAKS") == "1":
        hard_leaks = [lk for lk in leaks if not lk.soft]
        if hard_leaks:
            pytest.fail(format_leaks(nodeid, hard_leaks), pytrace=False)


def pytest_terminal_summary(terminalreporter):
    """List the tests that leaked threads, worst offenders first."""
    if not _thread_leaks:
        return
    terminalreporter.section("thread leaks")
    ranked = sorted(_thread_leaks.items(), key=lambda kv: -len(kv[1]))
    for nodeid, names in ranked[:20]:
        terminalreporter.write_line(f"{len(names):3d}  {nodeid}  {sorted(set(names))}")
    if len(ranked) > 20:
        terminalreporter.write_line(f"... and {len(ranked) - 20} more")
    terminalreporter.write_line(
        "Leaked threads can race main-thread dict iteration in unrelated files. "
        "Re-run with GPTME_STRICT_THREAD_LEAKS=1 to fail on leak."
    )


@pytest.fixture(autouse=True)
def trust_project_shell_in_tests(monkeypatch):
    """Tests author their own gptme.toml; skip the TOFU prompt.

    ``get_prompt()`` defaults to ``interactive=True``, which would otherwise
    call ``input()`` (pytest OSError) or skip ``context_cmd`` (false denials).
    Gate-unit tests in ``test_config_trust.py`` turn this off again.
    The env var covers subprocesses; this process already read it at import.
    """
    from gptme.config import trust

    monkeypatch.setenv("GPTME_TRUST_PROJECT_SHELL", "1")
    monkeypatch.setattr(trust, "_launcher_trusts_all", True)
    # Server tests call create_app(), which disables prompts process-wide.
    monkeypatch.setattr(trust, "_prompts_disabled", False)


@pytest.fixture(autouse=True)
def reduce_anthropic_retries(monkeypatch):
    """Reduce Anthropic API retries during tests to prevent timeouts.

    Anthropic API can have transient errors (5xx, overloaded) that trigger
    exponential backoff retries. With default max_retries=5 and 60s timeout
    per retry, a test with 2 sequential subagents can take ~10.5 minutes,
    causing GitHub Actions timeout (15 min).

    Reducing to max_retries=2 brings total time to ~4 minutes, well under
    the timeout while still allowing some retry resilience.
    """
    # Set environment variable to limit retries during tests
    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "2")
    # A limit the developer exported for their own gptme must not decide a test.
    monkeypatch.delenv("GPTME_LLM_MAX_RETRIES", raising=False)


@pytest.fixture(autouse=True)
def isolate_user_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Path]:
    """Keep default config reads/writes (including OAuth threads) off real HOME."""
    import gptme.config as config_module
    import gptme.config.trust as trust_module
    import gptme.config.user as user_module
    from gptme.config.core import _config_var

    # Keep fixture-owned files outside tmp_path: some tests audit every entry
    # there to prove config loading did not create or mutate files.
    config_file = tmp_path_factory.mktemp("user-config") / "config.toml"
    monkeypatch.setattr(user_module, "config_path", str(config_file))
    monkeypatch.setattr(config_module, "config_path", str(config_file))
    # The trust db is located separately from config_path, so a recorded decision
    # would otherwise land in the developer's real ~/.config/gptme.
    trust_db = config_file.with_name("project-trust.toml")
    monkeypatch.setattr(trust_module, "_trust_db_path", lambda: trust_db)
    # Config is context-local and can have been loaded during collection or by
    # the preceding test. Do not reuse it after changing the on-disk location.
    token = _config_var.set(None)
    try:
        yield config_file
    finally:
        _config_var.reset(token)


@pytest.fixture(autouse=True)
def isolate_output_format() -> Iterator[None]:
    """Start each test with text output and undo any format a test switched to.

    In-process callers such as ``gptme hooks run`` set the output format to
    JSON on the current context; without a reset that leaks to every later
    test on the same xdist worker.
    """
    from gptme.message import _output_format

    token = _output_format.set("text")
    try:
        yield
    finally:
        _output_format.reset(token)


@pytest.fixture(autouse=True)
def no_mcp_client_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's Claude Code/Codex/Cursor MCP servers out of tests.

    tests/test_mcp_imports.py unsets this on an isolated HOME.
    """
    monkeypatch.setenv("GPTME_MCP_IMPORT", "0")


@pytest.fixture(autouse=True)
def no_memory_lessons(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Keep tests off the developer's real memory dirs (CC project dir, user dir).

    Lesson auto-inclusion of memories is disabled, and memory roots point at an
    empty per-test dir, so tests that mock ``get_config`` (which defeats the
    env opt-out) still cannot read personal memories. Tests that exercise
    memories set their own ``GPTME_MEMORY_DIRS``; tests of default root
    resolution unset it. The memory-lesson cache is reset around each test.
    """
    from gptme.tools.lessons import _memory_lessons_var

    monkeypatch.setenv("GPTME_LESSONS_INCLUDE_MEMORIES", "false")
    # Outside tmp_path: some tests audit every entry there.
    monkeypatch.setenv("GPTME_MEMORY_DIRS", str(tmp_path_factory.mktemp("no-memories")))
    token = _memory_lessons_var.set(None)
    try:
        yield
    finally:
        _memory_lessons_var.reset(token)


@pytest.fixture(autouse=True)
def isolate_logs_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keep conversation/subagent logdirs out of the developer's real logs dir.

    Without this, tests that start subagents or conversations without an
    explicit logdir (e.g. ``subagent-test-*``) write into ``get_logs_dir()``,
    which is the live logs dir when the suite runs inside an agent session.
    Tests that need a specific root override ``GPTME_LOGS_HOME`` themselves.
    Created outside ``tmp_path`` because some tests audit every entry there.
    """
    # Numbered mktemp scans the whole pytest root on every call. Keep these
    # per-test directories in a separate subtree and allocate without a scan.
    root = tmp_path_factory.getbasetemp() / "logs-home"
    root.mkdir(exist_ok=True)
    monkeypatch.setenv("GPTME_LOGS_HOME", tempfile.mkdtemp(dir=root))


@pytest.fixture(autouse=True)
def isolate_worktree_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Keep even retained or mock-cleaned test worktrees out of the live base."""
    from gptme.util import git_worktree

    # Separate from tmp_path: some tests inspect all entries in that directory.
    root = tmp_path_factory.getbasetemp() / "worktree-bases"
    root.mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(dir=root))
    monkeypatch.setattr(git_worktree, "DEFAULT_WORKTREE_BASE", base)
    try:
        yield
    finally:
        # Tests may retain worktrees or mock the execution layer's cleanup.
        # Remove git registrations as well as directories, but only in our base.
        try:
            for worktree in base.iterdir():
                # Failed creation can leave a plain directory; don't let Git
                # walk up and mistake an enclosing checkout for its owner.
                if not (worktree / ".git").is_file():
                    continue
                try:
                    common_dir = subprocess.run(
                        ["git", "rev-parse", "--git-common-dir"],
                        cwd=worktree,
                        capture_output=True,
                        text=True,
                        check=True,
                        timeout=10,
                    ).stdout.strip()
                    # The worktree disappears before branch deletion; use its
                    # stable common Git directory for both cleanup operations.
                    repo_path = (worktree / common_dir).resolve()
                    git_worktree.cleanup_worktree(worktree, repo_path=repo_path)
                except (OSError, subprocess.SubprocessError) as exc:
                    logger.warning(
                        "Could not unregister test worktree %s: %s", worktree, exc
                    )
        finally:
            # Orphaned worktrees can point to an already-deleted temporary repo.
            shutil.rmtree(base, ignore_errors=True)


@pytest.fixture(autouse=True)
def clear_tools_before(isolate_user_config):
    # Clear all tools and cache to prevent test conflicts
    clear_tools()
    # Reset init state so tools are fully re-registered on next init() call.
    # Without this, the _init_done guard prevents init_tools() from re-running
    # after clear_tools(), leaving get_tool() returning None for all tools.
    _gptme_init._init_done = False
    # Reset config.chat to prevent stale tool allowlists from tests that call
    # setup_config_from_cli() (e.g. test_custom_tool_file_mixed_allowlist).
    # Without this, init_tools(allowlist=None) picks up the previous test's
    # chat.tools and loads only those tools, skipping standard tools like 'save'.
    from dataclasses import replace

    config = get_config()
    if config.chat is not None:
        set_config(replace(config, chat=None))


@pytest.fixture(autouse=True)
def cleanup_shell_after():
    """Clean up ShellSession after each test to prevent orphaned processes.

    This is critical for CI where orphaned bash processes can cause
    the test runner to hang during cleanup (Issue #910).
    """
    from gptme.util.workspace import (
        _promoted_next_cwd,
        _promoted_next_state,
        _sandbox_root,
    )

    sandbox_token = _sandbox_root.set(None)
    yield
    # Close shell if it exists (using ContextVar API)
    shell = shell_module._shell_var.get()
    if shell is not None:
        try:
            shell.close()
        except Exception as e:
            logger.warning(f"Error closing shell during test cleanup: {e}")
        shell_module._shell_var.set(None)
    # A leaked `_workspace_cwd` makes `ShellSession._set_cwd` skip its
    # process-wide `os.chdir()` in the *next* test too (it only chdirs when
    # `get_workspace_cwd() is None`), so a server test that calls
    # `set_workspace_cwd()` silently breaks an unrelated CLI-style shell test
    # run afterward on the same worker (gptme/gptme#3850). pytest runs tests
    # synchronously in one thread/context, so a bare `ContextVar.set()` with
    # no matching `.reset()` persists past the test that made it.
    shell_module._workspace_cwd.set(None)
    # Foreground promotion seeds the next shell's cwd/state here; a leaked
    # seed makes `get_workspace_cwd()` resolve later tests' relative paths
    # into the promoting test's tmp_path.
    _promoted_next_cwd.set(None)
    _promoted_next_state.set(None)
    _sandbox_root.reset(sandbox_token)


@pytest.fixture(autouse=True)
def reset_allow_hosts_after():
    """Reset the URL host allowlist ContextVar after each test.

    ``set_session_allow_hosts()`` stores policy in a ContextVar.  pytest runs
    tests synchronously in one thread/context, so a bare ``ContextVar.set()``
    with no matching ``.reset()`` persists past the test that made it.  Without
    this fixture, ``test_url_safety.py::test_empty_allowlist_blocks_all_hosts``
    leaves ``_allow_hosts_var`` set to ``[]`` for every subsequent test on the
    same xdist worker, causing ``TestPlaywrightMarkdownResponse`` (and others)
    to fail with "Host 'x' is not in the session's allowed-hosts list ()".
    """
    yield
    from gptme.tools._url_safety import set_session_allow_hosts

    set_session_allow_hosts(None)


@pytest.fixture(autouse=True)
def cleanup_session_health_monitor(detect_leaked_threads):
    """Stop the session health monitor and clear SessionManager state after each test.

    The health monitor is a module-level singleton thread, started by every
    ``create_app()``. Without this fixture the thread leaks for the rest of the
    xdist worker's life, racing with any test that writes to
    ``SessionManager._sessions`` directly and causing
    ``RuntimeError: dictionary changed size during iteration``.

    Depends on ``detect_leaked_threads`` so this teardown is guaranteed to run
    *before* the leak check, regardless of autouse fixture instantiation order:
    a stopped thread must not be reported as a leak.
    """
    yield
    try:
        try:
            from gptme.server.session_step import (
                stop_peer_wake_monitor,
                stop_session_health_monitor,
            )

            stop_peer_wake_monitor()
            stop_session_health_monitor()
        except ImportError:
            pass
        try:
            from gptme.server.session_models import SessionManager

            with SessionManager._lock:
                SessionManager._sessions.clear()
                SessionManager._conversation_sessions.clear()
                SessionManager._conversation_locks.clear()
        except ImportError:
            pass
    except Exception as e:
        logger.warning(f"Error during session health monitor cleanup: {e}")


@pytest.fixture(autouse=True)
def cleanup_subagents_after(isolate_worktree_base):
    """Clean up subagent threads and subprocesses after each test.

    Subagent threads are daemon threads that should die with the parent,
    but explicitly clearing them prevents potential issues.
    Subprocesses in subprocess mode need explicit termination.
    """
    yield
    # Interrupt in-progress LLM retry backoff sleeps before joining subagent
    # threads. The retry decorators sleep through exponential backoff (1+2+4+8s
    # = 15s+), far past the 2s join timeout below — without this, a thread
    # stuck in backoff leaks past teardown, later mutates sys.modules via lazy
    # imports, and races any main-thread iteration of it in an unrelated test
    # file ("dictionary changed size during iteration").
    # Scoped to the registered subagent threads only (not process-wide) so
    # unrelated background LLM work in the same pytest worker is unaffected.
    with _subagents_lock:
        # Make a copy to iterate over to avoid "dictionary changed size during iteration"
        # if another thread or setup_method modifies _subagents during cleanup
        subagents_copy = list(_subagents)
    for subagent in subagents_copy:
        # Subprocess launchers don't call backoff_wait(), so interrupt_thread()
        # would create a stale pre-signaled event whose ident could be reused by
        # a later real-LLM thread, aborting its first retry immediately.
        if subagent.thread is not None and subagent.execution_mode != "subprocess":
            interrupt_thread(subagent.thread)
    # Use try/finally so _subagents.clear() and _reset_slot_sem() always run
    # even if pytest-timeout interrupts the join/terminate phase.  The 5s
    # timeouts used here (thread join + process wait) together with pytest's
    # 10s teardown limit left no room — if the thread was still alive the full
    # sequence could take exactly 10s, triggering the timeout and leaving shared
    # globals dirty for the next test.  Shorter timeouts give headroom.
    try:
        for subagent in subagents_copy:
            # Clean up threads (5s cap — well under the 10s teardown limit)
            # Increased from 2s to handle longer exponential backoff in retry decorators
            if subagent.thread is not None and subagent.thread.is_alive():
                subagent.thread.join(timeout=5.0)
            # Clean up subprocesses (subprocess mode)
            if subagent.process is not None and subagent.process.poll() is None:
                subagent.process.terminate()
                try:
                    subagent.process.wait(timeout=2.0)
                except Exception:
                    # Force kill if graceful termination fails
                    subagent.process.kill()
        # Leak check: warn loudly if a thread survived the join above so a
        # future flake ("dictionary changed size during iteration" in an
        # unrelated test) can be traced back to this test.
        for subagent in subagents_copy:
            if subagent.thread is not None and subagent.thread.is_alive():
                logger.warning(
                    "Subagent thread leaked past teardown: "
                    f"{subagent.agent_id} ({subagent.thread.name})"
                )
    finally:
        # Always reset shared state so subsequent tests start clean,
        # even if the join/terminate phase above was interrupted.
        with _subagents_lock:
            _subagents.clear()
            _shadowed_subagents.clear()
        # Clear cached terminal results too; many tests intentionally reuse agent IDs
        # like "explorer"/"checker", and the queued-cancel guards now treat a stale
        # cached result as "already completed" and skip the new launch.
        with _subagent_results_lock:
            _subagent_results.clear()
        # Drain stale subagent notification queues so leftover completions or
        # progress events from one test cannot short-circuit background-wait
        # tests running later on the same xdist worker.
        for subagent_queue in (_completion_queue, _progress_queue):
            while True:
                try:
                    subagent_queue.get_nowait()
                except queue.Empty:
                    break
        # Reset the concurrency semaphore so monitor threads from this test
        # don't starve the next test when running under xdist.  Monitor threads
        # capture the old semaphore object in their closure, so they release the
        # old sem (harmless) while the next test gets a fresh one.
        _reset_slot_sem()


@pytest.fixture(autouse=True)
def no_leaked_current_log():
    """Start without a current conversation: file writes are recorded for it."""
    from gptme.logmanager.manager import _current_log_var

    _current_log_var.set(None)


@pytest.fixture(autouse=True)
def no_leaked_cost_warning_state():
    """Start without a pending cost warning or a recorded start of a turn.

    A test that runs a chat turn in-process leaves the turn start behind. Later
    tests on the same xdist worker then count all costs of their session as one
    turn, and get a warning they don't expect.
    """
    from gptme.hooks.cost_awareness import (
        _pending_warning_var,
        _turn_start_entry_count_var,
    )

    _pending_warning_var.set(None)
    _turn_start_entry_count_var.set(None)


@pytest.fixture(autouse=True)
def cleanup_confirm_hooks():
    """Clear leaked interactive confirmation hooks before and after each test.

    ``gptme/hooks/tests/test_cli_confirm.py`` lives outside ``tests/`` and
    registers ``cli_confirm`` on ``HookType.TOOL_CONFIRM``.  When it runs
    before ``tests/test_guardrail_hook.py`` on the same xdist worker, the
    leaked interactive hook prompts stdin and fails with ``EOFError``.
    """
    from gptme.hooks import HookType, unregister_hook

    for name in ("cli_confirm", "server_confirm"):
        unregister_hook(name, HookType.TOOL_CONFIRM)
    yield
    for name in ("cli_confirm", "server_confirm"):
        unregister_hook(name, HookType.TOOL_CONFIRM)


@pytest.fixture
def temp_file():
    @contextmanager
    def _temp_file(content):
        # Create a temporary file with the given content
        temporary_file = tempfile.NamedTemporaryFile(
            encoding="utf-8", delete=False, mode="w+"
        )
        try:
            temporary_file.write(content)
            temporary_file.flush()
            temporary_file.close()
            yield temporary_file.name  # Yield the path to the temporary file
        finally:
            # Delete the temporary file to ensure cleanup
            if os.path.exists(temporary_file.name):
                os.unlink(temporary_file.name)

    return _temp_file


@pytest.fixture(autouse=True)
def cleanup_logged_warnings():
    """Clear the log_warn_once cache between tests to ensure test isolation."""
    yield
    # Reset the module-level warning cache after each test
    try:
        from gptme.llm.models.resolution import _logged_warnings

        _logged_warnings.clear()
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def exclude_gh_tool(monkeypatch, clear_tools_before):
    """Keep the gh tool out of the default test toolchain.

    Autouse init_ loads every available tool before the CLI can pass --tools,
    and init() ignores a second call, so `--tools` cannot unload a tool loaded
    there. A requires_api CLI test then starts a live in-process agent; with gh
    in that toolchain it can talk to GitHub from the pytest worker.

    Mark the spec disabled_by_default instead of trimming the loaded registry:
    get_toolchain() skips disabled-by-default specs unless they are named in an
    allowlist, so the exclusion lives in tool discovery, nothing is mutated
    after init(), no test depends on load order, and an explicit
    init_tools(["gh"]) still loads gh.
    """
    from gptme.tools import gh as gh_tool_module

    # ToolSpec is a frozen dataclass, so swap the module-level spec for a copy
    # rather than mutating it in place.
    spec = copy.copy(gh_tool_module.tool)
    object.__setattr__(spec, "disabled_by_default", True)
    monkeypatch.setattr(gh_tool_module, "tool", spec)


@pytest.fixture(autouse=True)
def init_(monkeypatch, isolate_user_config, exclude_gh_tool):
    # Pass MODEL from env explicitly to avoid picking up stale config.chat.model
    # values left by server tests. When _init_done is reset per-test, init_model()
    # re-runs and would otherwise read the contaminated config instead of the test
    # environment's MODEL. Server tests now use fully-qualified model names
    # (e.g. "openai/gpt-4o-mini") to prevent provider validation errors.
    model = os.environ.get("MODEL")
    # Ensure OPENAI_BASE_URL is set when using local/test model.
    # Use monkeypatch so the env var is reverted after each test and doesn't
    # leak into subsequent tests that use a non-local provider.
    if model and model.startswith("local/") and not os.environ.get("OPENAI_BASE_URL"):
        monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:666")
    # init() registers /skill commands from a fresh LessonIndex, whose default
    # dirs are the developer's real ~/.config/gptme/lessons, ~/.agents/lessons
    # and ~/.claude/skills. Scanning those per test made every test read the
    # host's lessons (not hermetic) and cost ~200ms of setup per test on a
    # machine with ~1k lessons -- 3x the whole suite's runtime. Scope the
    # override to init() so tests that exercise lesson discovery are unaffected.
    from gptme.lessons.index import LessonIndex

    with monkeypatch.context() as m:
        m.setattr(LessonIndex, "_default_dirs", staticmethod(lambda: []))
        init(model, interactive=False, tool_allowlist=None, tool_format="markdown")


@pytest.fixture
def cleanup_tmux_sessions():
    """Clean up gptme_* tmux sessions before and after a test.

    This prevents cross-test contamination when tests run the gptme CLI
    which creates gptme_N sessions internally.
    """
    import subprocess

    def _cleanup():
        """Kill all gptme_* sessions except worker-specific ones."""
        import re

        # Match simple gptme_N sessions (N = digits only)
        # but NOT worker-specific ones like gptme_gw0_test_*
        simple_session_pattern = re.compile(r"^gptme_\d+$")

        try:
            result = subprocess.run(
                ["tmux", "list-sessions", "-F", "#{session_name}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                for session in result.stdout.strip().split("\n"):
                    session = session.strip()
                    if not session:
                        continue
                    if simple_session_pattern.match(session):
                        subprocess.run(
                            ["tmux", "kill-session", "-t", session],
                            check=False,
                            capture_output=True,
                            timeout=5,
                        )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass  # tmux not available or timed out

    # Cleanup before test
    _cleanup()
    yield
    # Cleanup after test
    _cleanup()


@pytest.fixture
def server_state_home(tmp_path_factory, monkeypatch):
    """Keep server-owned records (approvals, policies) out of the real state dir."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))


@pytest.fixture
def server_thread(monkeypatch, server_state_home):
    """Start a server in a thread for testing."""
    # Skip if flask not installed
    pytest.importorskip(
        "flask", reason="flask not installed, install server extras (-E server)"
    )

    from gptme.server import auth as _auth_mod  # fmt: skip
    from gptme.server.app import create_app  # fmt: skip

    # Set a known token so setup_conversation/event_listener can authenticate.
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-token-for-server-thread")
    # Reset the cached token so get_server_token() picks up the env var above
    # (it's a module-level singleton that persists between tests).
    monkeypatch.setattr(_auth_mod, "_server_token", None)
    monkeypatch.setattr(_auth_mod, "_auth_enabled", True)

    app = create_app()

    # Find a free port
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("localhost", 0))  # Let OS assign a free port
    port = s.getsockname()[1]
    s.close()

    # Configure the app for testing
    app.config["TESTING"] = True
    app.config["SERVER_NAME"] = f"localhost:{port}"

    # Start the server in a thread
    def run_server():
        with app.app_context():
            app.run(port=port, threaded=True)

    thread = threading.Thread(target=run_server)
    thread.daemon = True
    thread.start()

    # Give server time to start (so we don't get Connection Refused)
    time.sleep(0.5)

    return port  # Return the port to the test


class _SnapshotHandler(logging.Handler):
    """Store a shallow copy of each record as it was at emit time."""

    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(copy.copy(record))


@pytest.fixture
def server_error_records() -> Iterator[list[logging.LogRecord]]:
    """ERROR+ records logged under ``gptme.server``, snapshotted before root handlers run.

    ``caplog`` hangs off the root logger, so its records are the same objects
    every other root handler sees -- and some handlers mutate records in place
    (``multiprocessing_logging``'s wrapper clears ``exc_info`` after caching
    ``exc_text``). A handler on ``gptme.server`` itself runs before any root
    handler, and copying the record there makes ``exc_info`` assertions
    independent of whatever global logging state earlier tests left behind.
    """
    logger = logging.getLogger("gptme.server")
    handler = _SnapshotHandler(logging.ERROR)
    saved_level, saved_disabled, saved_propagate = (
        logger.level,
        logger.disabled,
        logger.propagate,
    )
    if logger.getEffectiveLevel() > logging.ERROR:
        logger.setLevel(logging.ERROR)
    logger.disabled = False
    logger.propagate = True
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved_level)
        logger.disabled = saved_disabled
        logger.propagate = saved_propagate


@pytest.fixture
def client(monkeypatch, server_state_home):
    pytest.importorskip("flask", reason="flask not installed; install -E server")
    from gptme.server.app import create_app  # fmt: skip

    # Disable auth for the generic test client so existing tests don't need tokens.
    # Auth-specific coverage lives in test_server_auth.py.
    monkeypatch.setenv("GPTME_DISABLE_AUTH", "true")

    app = create_app()

    with app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def setup_conversation(server_thread):
    """Create a conversation and return its ID, session ID, and port."""
    port = server_thread
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    conversation_id = f"test-tools-{worker_id}-{uuid.uuid4().hex}"

    # Create conversation with custom system prompt
    # Use "@log" to create workspace in the conversation's log directory
    resp = requests.put(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers={"Authorization": "Bearer test-token-for-server-thread"},
        json={
            "prompt": "You are an AI assistant for testing.",
            "config": {
                "chat": {
                    "workspace": "@log",
                }
            },
        },
        # pytest-timeout only covers the test body, not fixture setup.
        timeout=10,
    )
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    return port, conversation_id, session_id


@pytest.fixture()
def event_listener(setup_conversation):
    """Set up an event listener for the conversation."""
    port, conversation_id, session_id = setup_conversation
    events: queue.Queue = queue.Queue()
    event_sequence = []
    tool_id = None
    tool_output_received = False
    tool_executing_received = False

    def listen_for_events():
        nonlocal tool_id, tool_output_received, tool_executing_received
        resp = requests.get(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/events?session_id={session_id}",
            headers={"Authorization": "Bearer test-token-for-server-thread"},
            stream=True,
        )
        try:
            for line in resp.iter_lines():
                if line:
                    line_str = line.decode("utf-8")
                    if line_str.startswith("data: "):
                        event_data = json.loads(line_str[6:])
                        events.put(event_data)

                        # Track event types
                        if "type" in event_data:
                            event_type = event_data["type"]
                            event_sequence.append(event_type)

                            if event_type == "tool_pending":
                                tool_id = event_data.get("tool_id")
                            elif event_type == "tool_executing":
                                tool_executing_received = True
        except Exception as e:
            events.put({"error": str(e)})
        finally:
            resp.close()

    event_thread = threading.Thread(target=listen_for_events)
    event_thread.daemon = True
    event_thread.start()

    return {
        "port": port,
        "conversation_id": conversation_id,
        "session_id": session_id,
        "events": events,
        "event_sequence": event_sequence,
        "get_tool_id": lambda: tool_id,
        "is_tool_executing_received": lambda: tool_executing_received,
    }


@pytest.fixture
def mock_generation():
    """Create a mock generation with customizable output."""

    def create(responses: list[str]):
        response_iter = iter(responses)

        def mock_stream(
            messages, model, tools=None, max_tokens=None, temperature=None, top_p=None
        ):
            try:
                content = next(response_iter)
                # Yield the content as a single chunk that will be iterated over char by char
                yield [content]  # Wrap in list so it's only iterated once
            except StopIteration:
                yield ["No more responses"]

        return mock_stream

    return create


_LOCAL_FORM_HTML = """\
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Test Form</title></head>
<body>
<form>
  <input name="q" type="text" placeholder="Search" />
  <button type="submit">Go</button>
</form>
</body>
</html>
"""

_LOCAL_TEXT_HTML = """\
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Test Page</title></head>
<body>
<h1>Example Domain</h1>
<p>This domain is for use in documentation examples.</p>
<p><a href="#more">More information...</a></p>
<p id="more">Anchor target.</p>
</body>
</html>
"""


class _LocalHTMLHandler(http.server.BaseHTTPRequestHandler):
    """Minimal HTTP handler that serves a fixed HTML document."""

    html: str = ""

    def log_message(self, *args):  # suppress request logs in test output
        pass

    def do_GET(self):
        encoded = type(self).html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


@contextmanager
def _serve_local_html(html: str):
    """Serve a fixed HTML document from a background thread; yield its URL."""
    handler = type("_Handler", (_LocalHTMLHandler,), {"html": html})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


_LOCAL_LINKS_HTML = """\
<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Test Links</title></head>
<body>
<h1>Erik Bjäreholt</h1>
<p>Projects: <a href="https://activitywatch.net/">ActivityWatch</a></p>
</body>
</html>
"""


def make_text_pdf(pages: int) -> bytes:
    """Build a minimal PDF whose page ``n`` reads ``Page n of N. Abstract
    introduction method result.`` (text that pypdf can extract)."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids ["
        + b" ".join(f"{3 + 2 * i} 0 R".encode() for i in range(pages))
        + f"] /Count {pages} >>".encode(),
    ]
    font_id = 3 + 2 * pages
    for i in range(pages):
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] "
            + f"/Contents {4 + 2 * i} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        text = f"Page {i + 1} of {pages}. Abstract introduction method result."
        stream = f"BT /F1 10 Tf 10 50 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)


@contextmanager
def _serve_local_resource(
    body: bytes,
    content_type: str,
    head_status: int = 200,
    extra_headers: dict[str, str] | None = None,
    browsers_only: bool = False,
    works_once: bool = False,
    stall_browsers: bool = False,
    browser_header_delay: float = 0,
):
    """Serve one fixed resource; HEAD answers ``head_status`` (with no body).

    ``browsers_only``: python-requests gets a 403. ``works_once``: the first GET
    gets it, later ones a 410. ``stall_browsers``: a browser gets half the
    body and then nothing more; python-requests gets all of it.
    """
    gets: list[str] = []
    closing = threading.Event()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_response(head_status)
            if head_status == 200:
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
            else:
                self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            agent = self.headers.get("User-Agent", "")
            if browsers_only and "python-requests" in agent:
                self.send_error(403)
                return
            if works_once and self.path == "/file":
                gets.append(agent)
                if len(gets) > 1:
                    self.send_error(410)
                    return
            if browser_header_delay and "python-requests" not in agent:
                closing.wait(browser_header_delay)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if stall_browsers and "python-requests" not in agent:
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                closing.wait(30)
                return
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/file"
    finally:
        closing.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture()
def local_pdf_url():
    """URL of a local 12-page PDF; stands in for a paper on arxiv.org."""
    with _serve_local_resource(make_text_pdf(12), "application/pdf") as url:
        yield url


@pytest.fixture()
def local_pdf_head_refused_url():
    """Like ``local_pdf_url``, but the server answers HEAD with 403."""
    with _serve_local_resource(
        make_text_pdf(12), "application/pdf", head_status=403
    ) as url:
        yield url


@pytest.fixture()
def local_browsers_only_pdf_url():
    """A PDF the server gives only to a browser; HEAD gets a 405."""
    with _serve_local_resource(
        make_text_pdf(3), "application/pdf", head_status=405, browsers_only=True
    ) as url:
        yield url


@pytest.fixture(params=[0, 11.7], ids=["immediate-headers", "slow-headers"])
def local_slow_pdf_url(request):
    """A PDF that stalls in a browser, optionally using up its navigation budget."""
    with _serve_local_resource(
        make_text_pdf(3),
        "application/pdf",
        head_status=405,
        stall_browsers=True,
        browser_header_delay=request.param,
    ) as url:
        yield url


@pytest.fixture()
def local_one_time_pdf_url():
    """A PDF behind a link that works once; HEAD gets a 405."""
    with _serve_local_resource(
        make_text_pdf(3), "application/pdf", head_status=405, works_once=True
    ) as url:
        yield url


@pytest.fixture()
def local_one_time_page_url():
    """A web page behind a link that works once; HEAD gets a 405."""
    with _serve_local_resource(
        b"<html><body><h1>Address confirmed</h1></body></html>",
        "text/html",
        head_status=405,
        works_once=True,
    ) as url:
        yield url


@pytest.fixture()
def local_download_head_refused_url():
    """A URL that downloads a ZIP file; HEAD is answered with 503."""
    with _serve_local_resource(
        b"PK\x05\x06" + b"\x00" * 18,
        "application/zip",
        head_status=503,
        extra_headers={"Content-Disposition": 'attachment; filename="a.zip"'},
    ) as url:
        yield url


@pytest.fixture()
def local_links_page():
    """Serve a local page with a heading and an outbound link."""
    with _serve_local_html(_LOCAL_LINKS_HTML) as url:
        yield url


@pytest.fixture()
def local_form_page():
    """Serve a minimal HTML form page locally and yield its URL.

    Replaces external URLs (e.g. duckduckgo.com) in browser tests so the
    suite stays hermetic and free of network flakiness.
    """
    with _serve_local_html(_LOCAL_FORM_HTML) as url:
        yield url


@pytest.fixture()
def local_text_page():
    """Serve a minimal HTML text page locally and yield its URL.

    Replaces external URLs (e.g. example.com) in browser tests so the suite
    stays hermetic and free of network flakiness.
    """
    with _serve_local_html(_LOCAL_TEXT_HTML) as url:
        yield url


@pytest.fixture
def wait_for_event():
    """
    Wait for a specific event type in the event listener.

    Waiting for an event will mark all events before it as already awaited,
    so repeated calls don't wait for events before the last awaited one.
    """
    # max index awaited
    already_awaited = 0

    def wait(event_listener, event_type, timeout=10):
        nonlocal already_awaited
        start_time = time.time()
        seq = event_listener["event_sequence"]
        while time.time() - start_time < timeout:
            if event_type in seq[already_awaited:]:
                events_passed = seq[already_awaited:].index(event_type) + 1
                # print(seq[already_awaited : already_awaited + events_passed])
                already_awaited += events_passed
                # print(already_awaited)
                return True
            time.sleep(0.1)
        return False

    return wait


@pytest.fixture
def foreign_checkout(tmp_path: Path, monkeypatch):
    """Root in a bind-mounted checkout owned by uid 1000.

    Paths listed in the returned dict have that owner; every other path is uid 1000
    inside the checkout and root outside it.
    """
    from gptme.prompts import workspace

    if not hasattr(os, "getuid"):
        pytest.skip("ownership checks are POSIX-only")
    checkout = (tmp_path / "mnt" / "checkout").resolve()
    sub = checkout / "pkg"
    sub.mkdir(parents=True)
    (checkout / ".git").mkdir()
    (sub / "AGENTS.md").write_text("pkg rules")
    (sub / "main.py").write_text("x = 1")
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path.resolve())
    monkeypatch.setattr(os, "getuid", lambda: 0)
    owners: dict[Path, int] = {}

    def owner(p: Path, *, follow_symlinks: bool = True) -> int:
        r = p.resolve() if follow_symlinks else p.parent.resolve() / p.name
        for q in (r, *r.parents):
            if q in owners:
                return owners[q]
        return 1000 if r.is_relative_to(checkout) else 0

    monkeypatch.setattr(workspace, "_file_owner_uid", owner)
    return checkout, owners
