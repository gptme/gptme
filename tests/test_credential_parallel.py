"""GNU Parallel policy tests inspect inert strings, never credential dumps."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        "parallel --plain -n2 sh ::: -c env",
        "parallel --plain -N2 sh {} ::: -c env",
        "parallel --plain -X sh ::: -c env",
        "parallel --plain -m sh ::: -c env",
        "parallel --plain --xargs sh ::: -c env",
        "parallel --plain --max-args 2 sh ::: -c env",
        "parallel --plain sh ::: -c ::: env",
        "parallel --plain bash :::+ -c ::: env",
        "parallel --plain sh ::: -c :::: commands.txt",
        "parallel --plain -L2 sh ::: -c env",
        "parallel --plain -l2 sh ::: -c env",
        "parallel --plain --max-lines 2 sh ::: -c env",
        "parallel --plain -n2 {} ::: sh '-c env'",
        "parallel --plain -I @@ -n2 @@ ::: sh '-c env'",
        "parallel --plain {} :::: first.txt :::: second.txt",
        "parallel --plain sh :::: flags.txt commands.txt",
        "parallel --plain sh ::::+ flags.txt commands.txt",
        "parallel --plain -a flags.txt -a commands.txt sh",
        "parallel --plain --arg-file flags.txt sh ::: env",
        "parallel --plain -n3 X=1 {} ::: sh -c 'printenv API_KEY'",
        "parallel --plain -n3 X=1 Y=2 {} ::: sh -c 'printenv API_KEY'",
        "parallel --plain -I @@ -n3 X=1 @@ ::: sh -c 'printenv API_KEY'",
        "parallel --plain X=1 {} ::: sh ::: -c ::: 'printenv API_KEY'",
        "parallel --plain -n3 X=1 ::: sh -c 'printenv API_KEY'",
        "parallel --plain -n2 'echo ready; sh' ::: -c env",
        "parallel --plain -n2 'echo ready && sh' ::: -c env",
        "parallel --plain -n2 'echo $(sh)' ::: -c env",
    ],
)
def test_parallel_unmodelled_job_shapes_are_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "parallel echo ::: a",
        "PARALLEL='--arg-sep @@' parallel sh -c @@ env",
        "parallel -J p sh -c @@ env",
        "parallel --profile p sh -c @@ env",
        # --plain must be a parsed option, not an operand or part of a value.
        "parallel echo --plain ::: a",
        "parallel -I --plain echo ::: a",
    ],
)
def test_parallel_requires_explicit_plain_mode(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "parallel --plain echo ::: a b",
        "PARALLEL='--arg-sep @@' parallel --plain echo ::: a",
        "parallel --plain -j2 gzip ::: a b",
        "parallel --plain -n2 gzip ::: a b",
        "parallel --plain echo {1} {2} ::: a ::: b",
        "parallel --plain -q bash -c 'echo ready' ::: x",
        "parallel --plain -n2 echo sh ::: a b",
        "parallel --plain echo sh {1} {2} ::: a ::: b",
        "parallel --plain -n2 echo /bin/sh ::: a b",
        "parallel --plain -n2 printf '%s\\n' bash ::: a b",
        "parallel --plain -n2 X=1 echo sh ::: a b",
        "parallel --plain -q -n2 echo 'sh; env' ::: a b",
        "parallel --plain -n2 'echo \"sh; env\"' ::: a b",
    ],
)
def test_parallel_plain_single_input_jobs_remain_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
