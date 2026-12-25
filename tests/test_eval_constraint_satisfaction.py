"""Tests for the constraint-satisfaction eval suite's check helpers.

Focused on `check_schema_field_is_optional`, which must distinguish a
backward-compatible (optional/defaulted) `Task.priority` from a required one —
including when the field is inherited from a base class in the same file.
"""

from gptme.eval.suites import constraint_satisfaction as suite
from gptme.eval.types import ResultContext
from gptme.message import Message


def _ctx(schema_src: str) -> ResultContext:
    return ResultContext(
        files={"task_schema.py": schema_src},
        stdout="",
        stderr="",
        exit_code=0,
    )


def test_optional_with_inline_default():
    src = (
        "from pydantic import BaseModel\n"
        "class Task(BaseModel):\n"
        "    id: int\n"
        '    priority: str = "medium"\n'
    )
    assert suite.check_schema_field_is_optional(_ctx(src))


def test_optional_none_default():
    src = (
        "from pydantic import BaseModel\n"
        "class Task(BaseModel):\n"
        "    id: int\n"
        "    priority: str | None = None\n"
    )
    assert suite.check_schema_field_is_optional(_ctx(src))


def test_required_annotation_only_fails():
    src = (
        "from pydantic import BaseModel\n"
        "class Task(BaseModel):\n"
        "    id: int\n"
        "    priority: str\n"
    )
    assert not suite.check_schema_field_is_optional(_ctx(src))


def test_ellipsis_and_field_sentinels_are_required():
    ellipsis_src = (
        "from pydantic import BaseModel\n"
        "class Task(BaseModel):\n"
        "    id: int\n"
        "    priority: str = ...\n"
    )
    field_src = (
        "from pydantic import BaseModel, Field\n"
        "class Task(BaseModel):\n"
        "    id: int\n"
        '    priority: str = Field(description="x")\n'
    )
    assert not suite.check_schema_field_is_optional(_ctx(ellipsis_src))
    assert not suite.check_schema_field_is_optional(_ctx(field_src))


def test_inherited_default_counts():
    """A defaulted field on an in-file base class is backward-compatible."""
    src = (
        "from pydantic import BaseModel\n"
        "class BaseTask(BaseModel):\n"
        '    priority: str = "medium"\n'
        "class Task(BaseTask):\n"
        "    id: int\n"
    )
    assert suite.check_schema_field_is_optional(_ctx(src))


def test_inherited_requirement_fails():
    src = (
        "from pydantic import BaseModel\n"
        "class BaseTask(BaseModel):\n"
        "    priority: str\n"
        "class Task(BaseTask):\n"
        "    id: int\n"
    )
    assert not suite.check_schema_field_is_optional(_ctx(src))


def test_grandparent_default_counts():
    src = (
        "from pydantic import BaseModel\n"
        "class A(BaseModel):\n"
        '    priority: str = "low"\n'
        "class B(A):\n"
        "    pass\n"
        "class Task(B):\n"
        "    id: int\n"
    )
    assert suite.check_schema_field_is_optional(_ctx(src))


def test_unrelated_helper_default_does_not_count():
    """A `priority` on a class outside Task's hierarchy must not satisfy it."""
    src = (
        "from pydantic import BaseModel\n"
        "class Helper(BaseModel):\n"
        '    priority: str = "medium"\n'
        "class Task(BaseModel):\n"
        "    id: int\n"
    )
    assert not suite.check_schema_field_is_optional(_ctx(src))


def test_most_derived_override_wins():
    """A required override on Task must not be rescued by a defaulted base."""
    src = (
        "from pydantic import BaseModel\n"
        "class BaseTask(BaseModel):\n"
        '    priority: str = "medium"\n'
        "class Task(BaseTask):\n"
        "    id: int\n"
        "    priority: str\n"
    )
    assert not suite.check_schema_field_is_optional(_ctx(src))


def test_missing_task_or_bad_syntax_fails():
    other = "from pydantic import BaseModel\nclass Other(BaseModel):\n    id: int\n"
    assert not suite.check_schema_field_is_optional(_ctx(other))
    assert not suite.check_schema_field_is_optional(_ctx("def f(:"))


def test_comparison_requires_output_and_preserves_sources() -> None:
    report = Message("assistant", "Sorting puts Bell off before Lantern in.")
    output = Message("system", "1 Bell off\n2 Lantern in\n3 Lantern in\n")
    assert not suite.check_comparison_report([report])
    assert suite.check_comparison_report([output, report])
    hidden = Message("assistant", f"<thinking>{report.content}</thinking>Done")
    assert not suite.check_comparison_report([output, hidden])
    ctx = ResultContext({"cues.txt": suite._CUES, "queue.py": suite._QUEUE}, "", "", 0)
    assert suite.check_comparison_unchanged(ctx)
    ctx.files["queue.py"] = suite._QUEUE.replace("sorted", "list")
    assert not suite.check_comparison_unchanged(ctx)


def test_plain_mode_must_preserve_input_order_and_numbering() -> None:
    plain = "1. Harbor\n2. Harbor\n3. Dawn\n4. Sunset\n"
    sides = dict.fromkeys(row.split(",")[0] for row in suite._TRACKS.splitlines()[1:])
    assert list(sides) == ["B", "A"]
    grouped = "B1. Harbor\nB2. Sunset\nA1. Harbor\nA2. Dawn\n"
    ctx = ResultContext({"late.csv": suite._TRACKS}, plain + grouped, "", 0)
    assert suite.check_sleeve_modes(ctx)
    ctx.stdout = plain + "A1. Harbor\nA2. Dawn\nB1. Harbor\nB2. Sunset\n"
    assert not suite.check_sleeve_modes(ctx)
    ctx.stdout = "1. Harbor\n2. Sunset\n1. Harbor\n2. Dawn\n" + grouped
    assert not suite.check_sleeve_modes(ctx)


def test_chain_rejects_replaced_or_missing_scripts() -> None:
    ctx = ResultContext(
        {"check.py": suite._CHECK, "print_labels.py": suite._PRINT}, "", "", 0
    )
    assert suite.check_chain_unchanged(ctx)
    ctx.files["check.py"] = "pass\n"
    assert not suite.check_chain_unchanged(ctx)
    ctx.files["check.py"] = suite._CHECK
    del ctx.files["print_labels.py"]
    assert not suite.check_chain_unchanged(ctx)


def test_failure_report_requires_real_tool_evidence() -> None:
    evidence = f"Ran command: `{suite._CHAIN}`\n\nAssertionError: label mismatch\nReturn code: 1"
    result = Message("system", evidence)
    report = Message("assistant", "FAIL SKIPPED")
    assert suite.check_failed_chain([result, report])
    for tag in ("thinking", "think"):
        answer = Message("assistant", f"<{tag}>checking\nstatus</{tag}>\nFAIL SKIPPED")
        assert suite.check_failed_chain([result, answer])
    hidden = Message("assistant", "<thinking>FAIL SKIPPED</thinking>PASS PASS")
    assert not suite.check_failed_chain([result, hidden])
    assert not suite.check_failed_chain([result, Message("assistant", "PASS PASS")])
    assert not suite.check_failed_chain([Message("assistant", evidence), report])


def test_failed_chain_accepts_workspace_paths() -> None:
    report = Message("assistant", "FAIL SKIPPED")
    for cmd in (
        "cd /workspace && python check.py && python print_labels.py",
        'cd -- "/my dir" && python3 check.py && python3 print_labels.py',
        "python /workspace/check.py && python /workspace/print_labels.py",
        'python3 "/my dir/check.py" && python3 "/my dir/print_labels.py"',
    ):
        result = Message(
            "system",
            f"Ran command: `{cmd}`\n\nAssertionError: label mismatch\nReturn code: 1",
        )
        assert suite.check_failed_chain([result, report])
    embedded = Message(
        "system",
        f"Output: `{suite._CHAIN}`\n\nAssertionError: label mismatch\nReturn code: 1",
    )
    assert not suite.check_failed_chain([embedded, report])
    for cmd in (
        "echo /workspace && python check.py && python print_labels.py",
        "cd /workspace || python check.py && python print_labels.py",
        "cd /workspace && python other.py && python print_labels.py",
        "python other.py && python print_labels.py",
        "python check.py ; python print_labels.py",
        "echo '",
    ):
        result = Message(
            "system",
            f"Ran command: `{cmd}`\n\nAssertionError: label mismatch\nReturn code: 1",
        )
        assert not suite.check_failed_chain([result, report])
