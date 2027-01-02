"""A native call without a required argument is refused, and a nullable one is not."""

# Annotations stay source text here, as in plugins written with this import.
from __future__ import annotations

from typing import Optional

import pytest

from gptme.tools._required_args import (
    accepts_null,
    missing_required,
    missing_required_error,
)
from gptme.tools.base import Parameter, ToolFunction


def _nullable(x: str | None, y: Optional[str], z: None | int, w: str) -> None:  # noqa: UP045
    """Three nullable required parameters and one that is not."""


def test_string_annotations_of_nullable_parameters_accept_null() -> None:
    params = ToolFunction.from_callable(_nullable).parameters
    # Without evaluated annotations the types are the source text.
    assert [p.type for p in params] == [
        "str | None",
        "Optional[str]",
        "None | int",
        "str",
    ]
    kwargs = {"x": None, "y": None, "z": None, "w": None}
    assert [p.name for p in missing_required(params, kwargs)] == ["w"]


@pytest.mark.parametrize(
    "ptype",
    [
        "Union[str, None]",
        "Optional[str]",
        "typing.Optional[list[int]]",
        "str | None",
        "None | str",
        "typing.Union[list[int], None]",
        "Union[str, int | None]",
        "Union[str, None] | int",
        "dict[str, int] | None",
        "any",
        "None",
        "NoneType",
        "types.NoneType",
        "str | NoneType",
        "Union[str, types.NoneType]",
        "Literal[None]",
        'Literal["a", None]',
        'typing.Literal["a", None]',
        'Literal["a"] | None',
        'Literal["a"] | Literal[None]',
        None,
        ["string", "null"],
    ],
)
def test_types_that_allow_null(ptype) -> None:
    assert accepts_null(Parameter(name="p", type=ptype, required=True))


@pytest.mark.parametrize(
    "ptype",
    [
        "str",
        "string",
        "Union[str, int]",
        "Union[list[None], str]",
        "Union[list[None], str] | int",
        "Union[dict[str, None], int]",
        "Union[Callable[[int], None], str]",
        "dict[str, int | None]",
        "list[None]",
        'Literal["None"]',
        'Literal["a", "b"]',
        ["string"],
    ],
)
def test_types_that_do_not_allow_null(ptype) -> None:
    assert not accepts_null(Parameter(name="p", type=ptype, required=True))


def test_error_says_what_each_missing_argument_is() -> None:
    code = Parameter(
        name="code",
        type="string",
        description='One call to one of this tool\'s functions, e.g. subagent("a")',
        required=True,
    )
    bare = Parameter(name="other", type="string", required=True)
    error = missing_required_error("subagent", [code, bare], {"agent_id": "beta"})
    first = (
        "Error: the `subagent` call is missing required argument(s) code, other "
        "(it got agent_id), so it was not run."
    )
    assert error.splitlines() == [
        first,
        '- `code`: One call to one of this tool\'s functions, e.g. subagent("a")',
    ]
