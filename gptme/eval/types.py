from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

from typing_extensions import NotRequired

if TYPE_CHECKING:
    # Type-only: importing gptme.message/gptme.tools costs ~85 ms and is not
    # needed to build eval specs (gptme-eval --help).
    from ..message import Message
    from ..tools import ToolFormat
    from .cost import CostSummary

# Values of gptme.tools.base.ToolFormat, kept literal so this module stays
# light; tests/test_import_boundaries.py pins them to the Literal.
TOOL_FORMATS = ("markdown", "xml", "tool")

Files = dict[str, str | bytes]
Status = Literal["success", "error", "timeout"]


def never_answered(status: str | None, num_steps: int, tokens_output: int) -> bool:
    """Whether an eval failed before the model gave any reply.

    That is a missing API key, an unknown model or a provider outage. It is a
    fault of the setup, so it must not count as a failed test of the model.
    """
    return status == "error" and num_steps == 0 and tokens_output == 0


def csv_row_never_answered(row: dict[str, str]) -> bool:
    """`never_answered` for a row of ``eval_results.csv``.

    Rows from before these columns existed can't be told apart, so they count.
    """
    try:
        return never_answered(
            row.get("Status"), int(row["Num Steps"]), int(row["Tokens Output"])
        )
    except (KeyError, TypeError, ValueError):
        return False


# Models where markdown format produces systematic continuation failures.
# These are routed to "tool" format when no explicit format is requested.
#
# Failure modes (annotated from 2026-08-23/24 eval runs):
#   fable-5:    ~83% failure — continuation_post_tool: model stops after last
#               tool call, emitting an empty final message (evaluator can't verify)
#   haiku-4.5:  ~75% failure — continuation_pre_tool: model writes prose code
#               blocks instead of executing save/shell tool calls; workspace unchanged
#
# Sonnet-4.6 on tool format has high pass rate with no systematic failure.
DEFAULT_TOOL_FORMAT_MODELS: frozenset[str] = frozenset(
    {
        "claude-fable-5",
        # Providers use both dash- and dot-form Haiku 4.5 identifiers.
        "claude-haiku-4-5",
        "claude-haiku-4.5",
    }
)


def get_effective_format(model: str, requested_format: "ToolFormat") -> "ToolFormat":
    """Return the effective tool format, routing markdown→tool for affected models.

    Applied during auto-expansion of formats (when no explicit ``@format`` was
    given). Explicit ``model@markdown`` specs bypass this routing intentionally
    so callers can still test the failing format if needed.
    """
    if requested_format == "markdown" and any(
        m in model for m in DEFAULT_TOOL_FORMAT_MODELS
    ):
        return cast("ToolFormat", "tool")
    return requested_format


@dataclass(frozen=True)
class ModelConfig:
    """Type-safe model + tool format pair, replacing string concatenation with '@'."""

    model: str
    tool_format: "ToolFormat"

    def __str__(self) -> str:
        return f"{self.model}@{self.tool_format}"

    def to_dict(self) -> dict[str, str]:
        return {"model": self.model, "tool_format": self.tool_format}

    @classmethod
    def from_spec(
        cls, spec: str, default_format: "ToolFormat | None" = None
    ) -> "ModelConfig":
        """Parse a 'model@format' spec string into a ModelConfig.

        If the spec contains '@' and the suffix is a valid ToolFormat,
        it's treated as a format separator. Otherwise '@' is part of the
        model name (e.g. OpenRouter 'z-ai/glm-5@z-ai').
        """
        if "@" in spec:
            model, fmt = spec.rsplit("@", 1)
            if fmt in TOOL_FORMATS:
                return cls(model=model, tool_format=cast("ToolFormat", fmt))
            # '@' was part of model name, not a format separator
        if default_format is not None:
            return cls(model=spec, tool_format=default_format)
        raise ValueError(f"No tool format in spec '{spec}' and no default provided")


@dataclass
class ResultContext:
    """
    Context for the result of a test.
    """

    files: Files
    stdout: str
    stderr: str
    exit_code: int


@dataclass
class CaseResult:
    """
    Result of a single test case on the execution of a prompt.
    """

    name: str
    passed: bool
    duration: float

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "duration": self.duration}


@dataclass
class EvalResult:
    """
    Result of executing an eval.
    """

    name: str
    status: Status
    results: list[CaseResult]
    timings: dict[str, float]
    gen_stdout: str
    gen_stderr: str
    run_stdout: str
    run_stderr: str
    log_dir: Path
    workspace_dir: Path
    cost: "CostSummary | None" = field(default=None)
    tool_calls: int = field(default=0)
    """Number of runnable tool calls in the parent conversation log.

    For equal completion, fewer tool calls indicate a more efficient (cheaper,
    faster) session — a tool-efficiency signal that scales with the suite. Counts
    runnable tool-uses in assistant messages only (matching ``execute_msg``
    semantics); nested subagent tool-uses are not counted.
    """
    tokens_input: int = field(default=0)
    """Total input (prompt) tokens consumed during this eval task."""
    tokens_output: int = field(default=0)
    """Total output (completion) tokens generated during this eval task."""
    cost_usd: float | None = field(default=None)
    """Total cost in USD for this eval task, if model pricing is available."""
    cache_read_tokens: int = field(default=0)
    """Prompt-cache read tokens: input tokens served from cache (saved cost)."""
    cache_creation_tokens: int = field(default=0)
    """Prompt-cache write tokens: tokens used to populate the cache (extra cost)."""
    cache_hit_rate: float = field(default=0.0)
    """Fraction of input tokens served from cache (0.0–1.0)."""
    num_steps: int = field(default=0)
    """Number of LLM API calls made during this eval task (request_count).

    Each step is one generation round-trip. Combined with tokens_input this
    gives tokens-per-step — a cost lever independent of model choice.
    """

    @property
    def tokens_total(self) -> int:
        """Total tokens consumed (input + output) for this eval task."""
        return self.tokens_input + self.tokens_output

    @property
    def never_answered(self) -> bool:
        """Whether this eval failed before the model gave any reply."""
        return never_answered(self.status, self.num_steps, self.tokens_output)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "passed": all(c.passed for c in self.results) if self.results else False,
            "cases": [c.to_dict() for c in self.results],
            "timings": self.timings,
            "tool_calls": self.tool_calls,
            "tokens_input": self.tokens_input,
            "tokens_output": self.tokens_output,
            "tokens_total": self.tokens_total,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_hit_rate": self.cache_hit_rate,
            "num_steps": self.num_steps,
        }
        d["cost_usd"] = self.cost_usd  # always present; null when pricing unavailable
        if self.cost is not None:
            d["cost"] = self.cost.to_dict()
        return d


class EvalSpec(TypedDict):
    """
    Specification for an eval/test case.
    """

    name: str
    files: Files
    run: str
    prompt: str
    expect: dict[str, Callable[[ResultContext], bool]]
    check_log: NotRequired[dict[str, Callable[[list["Message"]], bool]]]
    """Optional trajectory checks against the parent conversation log.

    These are evaluated after generation using the messages stored in the eval
    conversation log, enabling checks on delegation/tool-use behavior in
    addition to file/stdout/stderr assertions.
    """
    tools: NotRequired[list[str]]
    task_type: NotRequired[Literal["structured_process", "creative_restructuring"]]
    """Task category for lesson injection gating.

    ``structured_process``: Clear step-by-step procedure; lessons help. Lesson injection
    enabled (default). ``creative_restructuring``: Open-ended synthesis; lessons may harm.
    Lesson injection suppressed. Unset = backward-compatible default (lessons enabled).
    """
    restore_files: NotRequired[list[str]]
    """Files to restore to original fixture content before the run phase.

    Use this for input files that the model may overwrite as a side-effect during
    generation (e.g. creating test data to verify a script), but where the run phase
    needs the original fixture content. Do NOT list files the model is supposed to
    modify as the goal of the task.
    """
