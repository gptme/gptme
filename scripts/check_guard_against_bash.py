#!/usr/bin/env python3
"""Compare the secret-file guard with what bash really does.

Makes random ``grep``, ``rg``, ``ag`` and ``cat`` commands with globs, runs each
in a real bash in a temporary folder that holds files with a made-up secret, and
looks whether the secret is printed. Then asks gptme about the same commands. The
globs are expanded under several settings of bash, because gptme runs the bash the
user has, with the user's settings.

For the commands that print the secret, it counts how many

- would run without a question (``is_allowlisted``), and
- read a secret file that ``reads_secret`` does not notice.

Run it before and after a change to ``gptme/guards/_secret_reach.py``::

    uv run python scripts/check_guard_against_bash.py --base origin/master

With ``--base`` it exits with 1 if the change lets a command through, or overlooks
one, that the base did not, and with 2 if the comparison itself failed. Needs a
POSIX system, bash and grep; rg and ag are used if they are installed.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SECRET = "zq7VALUEzq7"

# A setting that this bash does not know is ignored.
SETTINGS = {
    "default": "",
    "globskipdots off": "shopt -u globskipdots",
    "nocaseglob": "shopt -s nocaseglob",
    "dotglob": "shopt -s dotglob",
    "nullglob": "shopt -s nullglob",
    "globstar": "shopt -s globstar",
    "extglob": "shopt -s extglob",
}

SECRET_FILES = ["prod.env", ".env", "sub/prod.env", "N3/prod.env", "N4/prod.env"]
OTHER_FILES = [
    *["a.py", "sub/a.py", "x/a.py", "notes.txt", "sub/notes.txt"],
    *["client", "n1", "n2", ".a", ".b"],
]

GLOBS = [
    *[".*", ".?", ".[!x]*", ".e*", "*", "**", "?*", "*/", "*/*.env", "*/n*"],
    *["n*", "N*", "n?", "P*", "p*", "[a-n]*", "[!n]*", "[^n]*", "p[a-z]*", "?ub"],
    *["*.env", "*.py", "*.{py,env}", "{prod,x}.env", "{a.py,prod.env}"],
    *["{p,q}*", "{s,n}*", "{x,sub}/{a.py,prod.env}", "s*", "s*/", "su*", "./s*"],
]
# Only for the extglob setting: without it they are a syntax error in bash.
EXTENDED_GLOBS = [
    *["@(prod|x).env", "!(a).env", "?(prod).env", "*(p|r|o|d).env", "+([a-z]).env"],
    *["!(*.py)", "@(sub|x)", "s!(x)/*", "@(p|q)*", "sub/@(prod|a).@(env|py)"],
]
NAMES = [
    *[".", "./", "sub", "sub/", "./sub", "sub/.", "a.py", "notes.txt"],
    *["prod.env", "./prod.env", "sub/prod.env", ".env", "'p*'", '"*.env"', r"p\*"],
]
PATTERNS = [
    *["client", "client", "client_secret", "TODO", "zz", "c*", "n*", "p*"],
    *["-e client", "-e zz -e client", "-F client", "'c.*'", "-v zz"],
]
GREP_FILTERS = ["--include", "--exclude", "--exclude", "--exclude-dir", "--exclude-dir"]
PREFIXES = [""] * 14 + ["command ", "timeout 5 ", "LC_ALL=C ", "cd sub && "]
SUFFIXES = [""] * 10 + [" | head", " | cat", " 2>/dev/null"]


def random_command(rng: random.Random, tools: list[str], setting: str) -> str:
    """One command line. Everything in it comes from the lists above."""

    lists = [GLOBS, NAMES]
    if setting == "extglob":
        lists.append(EXTENDED_GLOBS)

    def names(counts: list[int]) -> list[str]:
        return [rng.choice(rng.choice(lists)) for _ in range(rng.choice(counts))]

    tool = rng.choices(tools, [12 if t == "grep" else 2 for t in tools])[0]
    if tool == "cat":
        words = [rng.choice(["cat", "head -5", "tail -n 5"]), *names([1, 1, 2])]
    else:
        if tool == "grep":
            start = rng.choice(["grep -r", "grep -r", "grep -rn", "grep -R", "grep"])
            filters = [
                rng.choice(GREP_FILTERS) + rng.choice([" ", " ", "="]) + name
                for name in names([0, 1, 1, 1, 2])
            ]
        else:
            start = tool + rng.choice(["", " -n", " --hidden"])
            # ag has no filter like that: its -g lists the files instead.
            flag = "--ignore " if tool == "ag" else "-g "
            filters = [flag + name for name in names([0, 1, 1])]
        body = [rng.choice(PATTERNS), *names([0, 0, 1, 1, 2])]
        words = [start, *(filters + body if rng.random() < 0.6 else body + filters)]
    return rng.choice(PREFIXES) + " ".join(words) + rng.choice(SUFFIXES)


def make_box(tmp: Path) -> Path:
    """A folder with secrets, inside one of its own: `..` must not lead out."""
    box = tmp / "outer" / "box"
    for name in [*SECRET_FILES, *OTHER_FILES]:
        path = box / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = f"client_secret={SECRET}" if name in SECRET_FILES else "client  # TODO"
        path.write_text(text + "\n", encoding="utf-8")
    return box


def prints_secret(command: str, setting: str, box: Path, bash: str) -> bool | None:
    """Whether bash prints the secret; None if the command took too long."""
    # The setting has to be on a line of its own to apply to the command.
    script = (
        f"{SETTINGS[setting]} 2>/dev/null\n{command}" if SETTINGS[setting] else command
    )
    env = {"PATH": os.environ["PATH"], "HOME": str(box.parent), "LC_ALL": "C.UTF-8"}
    try:
        result = subprocess.run(
            [bash, "--norc", "-c", script],
            cwd=box,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None
    return SECRET.encode() in result.stdout + result.stderr


def prints_in_no_setting(command: str, box: Path, bash: str) -> bool:
    """Whether bash keeps the secret under every setting; not if one took too long."""
    return all(prints_secret(command, s, box, bash) is False for s in SETTINGS)


def judge_here(source: Path, box: Path) -> None:
    """Worker: read commands from stdin, print what the gptme in ``source`` says."""
    import gptme
    from gptme.guards.secret_path import reads_secret
    from gptme.tools.shell_validation import is_allowlisted

    # Another installed gptme must not answer: the comparison would find no difference.
    loaded = Path(gptme.__file__).resolve()
    if not loaded.is_relative_to(source.resolve()):
        sys.exit(f"asked for the gptme in {source}, but got {loaded}")

    os.chdir(box)
    # Each command: does it run without a question, and is the read noticed?
    json.dump(
        [
            [bool(is_allowlisted(c, cwd=box)), bool(reads_secret(c, box))]
            for c in json.load(sys.stdin)
        ],
        sys.stdout,
    )


def judge(commands: list[str], source: Path, box: Path, jobs: int) -> dict:
    """What the gptme in ``source`` says about each command."""

    def run(part: list[str]) -> list[list[bool]]:
        result = subprocess.run(
            [sys.executable, __file__, "--judge", str(source), str(box)],
            input=json.dumps(part),
            env={**os.environ, "PYTHONPATH": str(source)},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    parts = [commands[i::jobs] for i in range(jobs)]
    with ThreadPoolExecutor(jobs) as pool:
        answers = pool.map(run, parts)
        return {
            command: tuple(answer)
            for part, answered in zip(parts, answers, strict=True)
            for command, answer in zip(part, answered, strict=True)
        }


def export(ref: str, target: Path) -> Path:
    """The gptme package as it is in ``ref``."""
    target.mkdir()
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", ref, "gptme"],
        stdout=subprocess.PIPE,
        check=True,
    )
    subprocess.run(["tar", "x", "-C", str(target)], input=archive.stdout, check=True)
    return target


def show(title: str, found: set[tuple[str, str]], limit: int) -> None:
    if found:
        print(f"\n{title}: {len(found)}")
        for command, setting in sorted(found, key=lambda f: (len(f[0]), f))[:limit]:
            print(f"  [{setting}] {command}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-n", type=int, default=4000, help="number of commands")
    parser.add_argument("--base", help="git ref to compare with")
    parser.add_argument("--seed", type=int, help="repeat an earlier run")
    parser.add_argument("--bash", default="bash", help="the bash to compare with")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--show", type=int, default=10, help="examples of each kind")
    parser.add_argument("--judge", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.judge:
        judge_here(*args.judge)
        return 0

    seed = random.randrange(10**6) if args.seed is None else args.seed
    rng = random.Random(seed)
    tools = [t for t in ["grep", "rg", "ag", "cat"] if shutil.which(t)]
    version = subprocess.run(
        [args.bash, "-c", "echo $BASH_VERSION"],
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"seed {seed}, bash {version.stdout.strip()}, {', '.join(tools)}")
    settings = [rng.choice(list(SETTINGS)) for _ in range(args.n)]
    tries = {(random_command(rng, tools, setting), setting) for setting in settings}

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder).resolve()
        box = make_box(tmp)
        ordered = sorted(tries)
        with ThreadPoolExecutor(args.jobs) as pool:
            results = pool.map(
                lambda t: prints_secret(t[0], t[1], box, args.bash), ordered
            )
            truth = dict(zip(ordered, results, strict=True))
        commands = sorted({command for command, _ in ordered})
        versions = {"now": judge(commands, REPO, box, args.jobs)}
        if args.base:
            source = export(args.base, tmp / "base")
            versions = {"base": judge(commands, source, box, args.jobs), **versions}

    leaks = [t for t, printed in truth.items() if printed]
    print(f"{len(truth)} commands, {len(leaks)} print the secret; of those:\n")
    unasked = {v: {t for t in leaks if said[t[0]][0]} for v, said in versions.items()}
    unseen = {
        v: {t for t in leaks if not said[t[0]][1]} for v, said in versions.items()
    }
    print(f"{'bash setting':18}{'print it':>9}", end="")
    print("".join(f"{f'unasked {v}':>14}{f'unseen {v}':>14}" for v in versions))
    totals = Counter(setting for _, setting in leaks)
    for setting in SETTINGS:
        counts = [
            sum(s == setting for _, s in found[v])
            for v in versions
            for found in (unasked, unseen)
        ]
        print(f"{setting:18}{totals[setting]:9}" + "".join(f"{c:14}" for c in counts))
    slow = sum(printed is None for printed in truth.values())
    if slow:
        print(f"{slow} commands took too long and were left out")

    if not args.base:
        show("Run without a question", unasked["now"], args.show)
        show("Not noticed", unseen["now"] - unasked["now"], args.show)
        return 0
    new = {
        "Run without a question, but not with the base": unasked["now"]
        - unasked["base"],
        "Not noticed, but noticed by the base": unseen["now"] - unseen["base"],
    }
    for title, found in new.items():
        show(title, found, args.show)
    # The price of a stricter guard: questions about commands that print nothing. The
    # guard doesn't know the setting, so a leak under any of them is a good question.
    asks = {
        (c, s)
        for (c, s), printed in truth.items()
        if printed is False and versions["base"][c][0] and not versions["now"][c][0]
    }
    # Most commands were tried under one setting only: try these under all.
    asked = sorted({c for c, _ in asks})
    with (
        tempfile.TemporaryDirectory() as folder,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        box = make_box(Path(folder).resolve())
        kept = pool.map(lambda c: prints_in_no_setting(c, box, args.bash), asked)
        harmless = {c for c, keeps in zip(asked, kept, strict=True) if keeps}
    asks = {(c, s) for c, s in asks if c in harmless}
    show("New questions about commands that do not print it", asks, args.show)
    return 1 if any(new.values()) else 0


if __name__ == "__main__":
    try:
        status = main()
    except Exception:
        # Python's own status for a crash is 1, which here means a worse guard.
        traceback.print_exc()
        status = 2
    sys.exit(status)
