"""The extra `find` checks must never allow what the whole-command scan refused.

The corpus crosses runner wrappers with `find` actions. `_MASTER_REFUSED` holds
the verdicts of `credential_output_reason` at d3ccc9ad4c, before those checks
were added: bit N is set when corpus case N was refused. Everything here is
classified as source text; nothing is executed.
"""

import base64
import itertools
import zlib

import pytest

from gptme.hooks._credential_output import credential_output_reason

_SECRET = '"$API_KEY"'
_END = r"\;"
# `{K}` marks where a wrapper takes the secret.
_WRAPPERS = [
    "",
    "env",
    "env -C {K}",
    "env -C{K}",
    "env --chdir={K}",
    "env -u {K}",
    "env --unset={K}",
    "env -u{K}",
    "env -S {K}",
    "env A={K}",
    "env -i A={K}",
    "env -- A={K}",
    "nice -n {K}",
    "nice -n{K}",
    "nice --adjustment {K}",
    "nice -{K}",
    "timeout {K}",
    "timeout -s {K} 5",
    "timeout --signal={K} 5",
    "timeout -k{K} 5",
    "timeout 5{K}",
    "stdbuf -o {K}",
    "stdbuf -o{K}",
    "stdbuf --output={K}",
    "ionice -c {K}",
    "ionice -n{K}",
    "ionice --class={K}",
    "ionice -p {K}",
    "chrt -p {K}",
    "command -v {K}",
    "sudo -l {K}",
    "chrt {K}",
    "chrt -T {K} 1",
    "taskset {K}",
    "taskset -c {K}",
    "flock {K}",
    "flock -w {K} l",
    "flock -E{K} l",
    "sudo -u {K}",
    "sudo -D {K}",
    "sudo --chdir={K}",
    "sudo A={K}",
    "doas -u {K}",
    "doas -C {K}",
    "runuser -u {K} --",
    "runuser -u {K}",
    "exec -a {K}",
    "time -o {K}",
    "time -f {K}",
    "xargs -I {K}",
    "xargs -a {K}",
    "setsid {K}",
    "nohup {K}",
    "command -- {K}",
    "nohup env -C {K}",
    "env -C {K} nice",
    "nice env -u {K}",
    "su -s /bin/sh -c {K}",
    "watch -x env -C {K}",
    "script -qc {K}",
    "{K}",
]
_COMMANDS = [
    "",
    "true",
    "echo r",
    "printf x",
    "find .",
    f"find . -exec echo r {_END}",
    f"find . -exec true {_END}",
]
_SIBLINGS = [
    "",
    f"-exec echo r {_END}",
    f"-exec true {_END}",
    "-print",
    f"-ok true {_END}",
]


def _corpus() -> list[str]:
    cases = []
    for wrapper, command in itertools.product(_WRAPPERS, _COMMANDS):
        wrapper = wrapper.replace("{K}", _SECRET)
        inner = f"{wrapper} {command}".strip()
        if not inner:
            continue
        for sibling in _SIBLINGS:
            cases.append(f"find . -exec {inner} {_END} {sibling}".strip())
            cases.append(f"find . {sibling} -exec {inner} {_END}")
        outer = f"{wrapper} find . ".lstrip()
        cases.extend(outer + sibling for sibling in _SIBLINGS)
    return cases


_MASTER_REFUSED = """
eNpjYICDP/wINsOPeAOFf+L/udmO/G9i/Lg/weGP/j9xno7/rMyP6g82/Ij/oy8hAJeFKIbKQhRD
ZSGKgbL/kQFIthtuFC6LmhiRLGJhRrKIA8hFWATkIiySYOBhYGNgbmA8wJDAAOQiLEpwQLIIxEWy
CKyYAaqXSIsEgHqPQt2MxyJkkxtQLcLNJceiBoqDDsUiFFcRa9E8xv/7/983fvD/+/9qegVdA0qq
Q7EI7Ei4RQ8kP/BUsNkw/6sHOjKeOIsAN8o0/w==
"""


@pytest.mark.slow
def test_find_checks_refuse_a_superset_of_the_whole_command_scan() -> None:
    cases = _corpus()
    bits = int.from_bytes(
        zlib.decompress(base64.b64decode(_MASTER_REFUSED)), byteorder="little"
    )
    refused = [case for index, case in enumerate(cases) if bits >> index & 1]
    # Guard the fixture itself: the verdicts only fit this exact corpus.
    assert (len(cases), len(refused)) == (6390, 2491)
    assert [case for case in refused if credential_output_reason(case) is None] == []
