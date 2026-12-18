from typing import TYPE_CHECKING, Any

from .info import SWEBenchInfo
from .utils import (
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PATCH,
    append_prediction,
    get_file_spans_from_patch,
    load_existing_predictions,
    load_instance,
    load_instances,
    setup_swebench_repo,
    write_predictions_jsonl,
)

if TYPE_CHECKING:
    from .evaluate import run_swebench_evaluation

__all__ = [
    "load_instances",
    "load_instance",
    "setup_swebench_repo",
    "get_file_spans_from_patch",
    "write_predictions_jsonl",
    "append_prediction",
    "load_existing_predictions",
    "run_swebench_evaluation",
    "SWEBenchInfo",
    "KEY_INSTANCE_ID",
    "KEY_MODEL",
    "KEY_PATCH",
]


def __getattr__(name: str) -> Any:
    # PEP 562: .evaluate imports gptme.eval.agents (-> llm, tools, httpx; ~290 ms),
    # which gptme-eval-swebench --help and the utils/info users do not need.
    if name == "run_swebench_evaluation":
        from .evaluate import run_swebench_evaluation

        globals()[name] = run_swebench_evaluation
        return run_swebench_evaluation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
