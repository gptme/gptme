#!/usr/bin/env bash
# Run a first tool call with the gptme on PATH, without a network or API key.
#
# Tests the installed package, not this checkout:
#   uv tool install gptme && bash scripts/smoke_first_tool_call.sh
#
# How it works: the built-in mock/echo model answers "Echo: <prompt>"
# (gptme/llm/llm_mock.py:_generate), so tool blocks in the prompt come back as
# an assistant message, and execute_msg (gptme/tools/__init__.py) runs each of
# them. This needs --no-stream: _reply_stream (gptme/llm/__init__.py) stops
# reading at the first complete tool block, so only `save` would ever run.
#
# gptme can exit 0 without having run every tool, so its exit code proves
# little. The check is a product of two random numbers: only the factors are in
# the prompt, so echoing the prompt cannot produce it.
set -euo pipefail

work=$(mktemp -d)
# Windows can refuse to delete a directory that is still in use; a leftover temp
# directory must not turn a passing run red.
trap 'cd / && rm -rf "$work" || true' EXIT
mkdir "$work/home" "$work/project"
cd "$work/project"
# A scratch home, so a local run on Linux or macOS neither reads nor writes your
# own config and logs. The unset variables would take precedence over HOME.
unset XDG_CONFIG_HOME XDG_DATA_HOME XDG_STATE_HOME GPTME_LOGS_HOME
export HOME="$work/home"

a=$((RANDOM + 10000))
b=$((RANDOM + 10000))
expected="saved-$a times $((a * b))"

fence='```'
prompt="First tool call.
${fence}save hello.txt
saved-$a
${fence}
${fence}shell
echo \"\$(cat hello.txt) times \$(($a * $b))\" | tee result.txt
${fence}
${fence}complete
${fence}"

fail() {
    echo "FAIL: $1" >&2
    exit 1
}

gptme --version
gptme --non-interactive --no-stream --model mock/echo "$prompt" \
    </dev/null 2>&1 | tee "$work/output.txt" || fail "gptme exited with an error"

[ -f hello.txt ] || fail "the save tool did not write hello.txt"
[ -f result.txt ] || fail "the shell tool did not run"
# tr: Windows tools may write CRLF.
result=$(tr -d '\r' <result.txt)
[ "$result" = "$expected" ] || fail "result.txt has '$result', expected '$expected'"
grep -qF "$expected" "$work/output.txt" || fail "gptme did not show the command's output"

echo "OK: save and shell ran ($expected)"
