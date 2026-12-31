"""Track a planner through its executor runs without inventing a conversation log."""

import threading
import time

from .types import Status, Subagent, ended_now, set_subagent_result_if_absent


def monitor_planner(
    planner: Subagent,
    dispatched: threading.Event,
    children: list[Subagent],
    timer: threading.Timer | None,
) -> None:
    """Publish the aggregate outcome of the exact runs launched by this planner."""
    try:
        dispatched.wait()
        while True:
            if planner.status(_exact=True).status != "running":
                return  # A timeout or explicit cancellation already owns the outcome.
            results = [child.status(_exact=True) for child in children]
            if all(result.status != "running" for result in results):
                break
            time.sleep(0.05)
        status: Status = next(
            (r.status for r in results if r.status != "success"), "success"
        )
        report = "\n\n".join(
            f"{child.agent_id}: {result.status}\n{result.result}"
            for child, result in zip(children, results, strict=True)
        )
        outcome = ended_now(status, report, planner.started_at)
        set_subagent_result_if_absent(planner.agent_id, outcome, attempt=planner)
    except Exception as error:
        set_subagent_result_if_absent(
            planner.agent_id,
            ended_now("failure", str(error), planner.started_at),
            attempt=planner,
        )
    finally:
        if timer is not None:
            timer.cancel()
