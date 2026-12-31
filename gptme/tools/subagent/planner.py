"""Track a planner through its executor runs without inventing a conversation log."""

import threading
import time

from .hooks import notify_completion
from .types import Status, Subagent, ended_now, set_subagent_result_if_absent


def finish_planner(planner: Subagent, status: Status, report: str) -> None:
    """Publish the aggregate result and wake its owning conversation once."""
    outcome = ended_now(status, report, planner.started_at)
    if set_subagent_result_if_absent(planner.agent_id, outcome, attempt=planner):
        notify_completion(
            planner.agent_id,
            status,
            report[:2000],
            parent_logdir=planner.parent_logdir,
            parent_branch=planner.parent_branch,
            run=planner,
        )


def monitor_planner(
    planner: Subagent,
    dispatched: threading.Event,
    children: list[Subagent],
    timer: threading.Timer | None,
) -> None:
    """Publish the aggregate outcome of the exact runs launched by this planner."""
    from .api import _wait_for_subprocess_outcome
    from .stop import _cancel_all

    def stop_children() -> None:
        # Dispatch may still be launching or awaiting a sequential child.
        # Keep stopping captured runs until dispatch has really finished.
        while not dispatched.is_set():
            _cancel_all(list(children), "Its planner stopped", wait=True)
            dispatched.wait(0.05)
        _cancel_all(list(children), "Its planner stopped", wait=True)

    try:
        while True:
            if planner.status(_exact=True).status != "running":
                stop_children()
                return
            if dispatched.is_set():
                results = [
                    _wait_for_subprocess_outcome(child, child.thread, 0, exact=True)
                    if child.execution_mode == "subprocess" and child.thread
                    else child.status(_exact=True)
                    for child in children
                ]
                if all(result.status != "running" for result in results):
                    break
            time.sleep(0.05)
        # Clarification and external waits belong to the named executor. Exposing
        # those statuses on the aggregate would let reply() respawn it as an executor.
        status: Status = (
            "success" if all(r.status == "success" for r in results) else "failure"
        )
        summary = "\n".join(
            f"{child.agent_id}: {result.status}"
            for child, result in zip(children, results, strict=True)
        )
        report = (
            summary
            + "\n\n"
            + "\n\n".join(
                f"{child.agent_id}: {result.status}\n{result.result}"
                for child, result in zip(children, results, strict=True)
            )
        )
        finish_planner(planner, status, report)
    except Exception as error:
        try:
            finish_planner(planner, "failure", str(error))
        finally:
            stop_children()
    finally:
        if timer is not None:
            timer.cancel()
