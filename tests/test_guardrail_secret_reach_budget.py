"""Secret-reach scan-budget regressions: every match gets its own share."""

import os
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.hooks.guardrails import _find_secret_path_in_cmd


def test_glob_match_scan_budget_is_shared_per_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # One operand (`*/`) matches two directories. The first, large match must
    # not spend the whole shared scan budget and hide a secret in the second.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").mkdir()
    for index in range(40):
        (tmp_path / "a" / f"junk{index:02d}.txt").write_text("no match\n")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "harmless.txt").write_text("no match\n")
    (tmp_path / "b" / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)

    # Order the entries so the secret in b/ is not the first one seen.
    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    # Patch only this module's `os` so pytest's own teardown keeps the real one.
    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN */")
    assert found is not None and found.endswith("zz.pem")


@pytest.mark.parametrize("command", ["cat */*.md", "grep TODO */*.md"])
def test_parent_that_cannot_be_opened_is_not_a_truncated_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    # More root entries than the listing budget makes the next glob component
    # try each root entry as a parent. A plain file cannot be opened as a
    # directory; the shell finds no matches there, so that must not fail closed.
    monkeypatch.chdir(tmp_path)
    for index in range(300):
        (tmp_path / f"plain{index:03d}").write_text("plain\n")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "x.md").write_text("TODO nothing\n")
    (tmp_path / "b" / "x.md").write_text("TODO nothing\n")
    (tmp_path / "a" / "k.pem").write_text("TOKEN=synthetic\n")

    assert _find_secret_path_in_cmd(command) is None
    assert _find_secret_path_in_cmd("cat */*.pem") is not None


def test_leftover_entries_keep_going_back_to_earlier_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # Default budget 256, matching a, b, c in that order: first shares are 85,
    # 85 and 5. Retrying a and b once leaves some of b/'s unused share, which
    # must go back to a/ again so its last entry (the secret) is reached.
    monkeypatch.chdir(tmp_path)
    for name, harmless in (("a", 159), ("b", 86), ("c", 5)):
        (tmp_path / name).mkdir()
        for index in range(harmless):
            (tmp_path / name / f"junk{index:03d}.txt").write_text("no match\n")
    (tmp_path / "a" / "zz.pem").write_text("TOKEN=synthetic\n")

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN */")
    assert found is not None and found.endswith("zz.pem")


def test_name_listing_read_error_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # The listing budget stops part-way through big/, then the name fallback
    # hits an OSError. The unknown tail must fail closed, not look like "no
    # match".
    monkeypatch.chdir(tmp_path)
    (tmp_path / "big").mkdir()
    for index in range(20):
        (tmp_path / "big" / f"junk{index:02d}.txt").write_text("no match\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 8)
    real_scandir = os.scandir
    calls = 0

    class FlakyScan:
        def __init__(self, path):
            nonlocal calls
            calls += 1
            self.entries = real_scandir(path)
            self.fail = calls > 1

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            if self.fail:
                raise OSError("simulated directory read error")
            return next(self.entries)

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": FlakyScan})
    )
    assert _find_secret_path_in_cmd("cat big/nomatch*") is not None


def test_many_glob_matches_do_not_starve_a_later_literal_operand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # A glob with many matches still counts as many shares, not one: the
    # literal directory after it must keep its own share of the budget.
    monkeypatch.chdir(tmp_path)
    for index in range(10):
        (tmp_path / f"dir{index}" / "x").mkdir(parents=True)
        (tmp_path / f"dir{index}" / "x" / "junk.txt").write_text("no match\n")
    for index in range(40):
        (tmp_path / "dir0" / "x" / f"extra{index:02d}.txt").write_text("no match\n")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "aaa.txt").write_text("no match\n")
    (tmp_path / "nested" / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 24)

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN dir*/x nested")
    assert found is not None and found.endswith("zz.pem")


def test_glob_listing_does_not_spend_the_scan_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # Resolving a glob over a large directory must not spend the entries the
    # literal directory after it needs for its shallow scan.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir()
    for index in range(40):
        (tmp_path / "logs" / f"junk{index:02d}.log").write_text("no match\n")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "aaa.txt").write_text("no match\n")
    (tmp_path / "nested" / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN logs/*.log nested")
    assert found is not None and found.endswith("zz.pem")


def test_expanded_literal_directory_matches_share_the_scan_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # An unquoted $VAR expansion can produce several literal (non-glob) matches
    # for one operand. Each match still needs its own share of the budget.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DIRS", "big nested")
    (tmp_path / "big").mkdir()
    for index in range(40):
        (tmp_path / "big" / f"junk{index:02d}.txt").write_text("no match\n")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "aaa.txt").write_text("no match\n")
    (tmp_path / "nested" / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN $DIRS")
    assert found is not None and found.endswith("zz.pem")


@pytest.mark.parametrize("command", ["grep -r TOKEN $DIRS", "grep -r TOKEN *"])
def test_harmless_file_matches_do_not_take_scan_shares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    from gptme.hooks import _secret_reach

    # An operand can match one directory beside many harmless files. The files
    # are still checked directly, but must not reserve a directory's scan share.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "aaa.txt").write_text("no match\n")
    (tmp_path / "config" / "zz.pem").write_text("TOKEN=synthetic\n")
    names = ["config"]
    for index in range(20):
        name = f"file{index:02d}.txt"
        (tmp_path / name).write_text("no match\n")
        names.append(name)
    monkeypatch.setenv("DIRS", " ".join(names))
    monkeypatch.setattr(_secret_reach, "_LIMIT", 16)

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd(command)
    assert found is not None and found.endswith("zz.pem")


def test_repeated_glob_listings_reuse_cached_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # After the listing budget is spent, a later glob over the same directory
    # reuses its names instead of scanning the directory again.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "big").mkdir()
    for index in range(40):
        (tmp_path / "big" / f"junk{index:02d}.txt").write_text("no match\n")
    monkeypatch.setattr(_secret_reach, "_LIMIT", 4)
    monkeypatch.setattr(_secret_reach, "_NAME_LIMIT", 100)
    real_scandir = os.scandir
    visited: list[str] = []

    class CountingScan:
        def __init__(self, path):
            self.entries = real_scandir(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.entries.close()

        def __iter__(self):
            return self

        def __next__(self):
            entry = next(self.entries)
            visited.append(entry.name)
            return entry

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": CountingScan})
    )
    assert _find_secret_path_in_cmd("cat big/nomatch* big/nomatch*") is None
    assert len(visited) <= 4 + 40


def test_unused_shares_go_back_to_a_cut_short_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # Default budget 256: a/ has 200 harmless files and then the secret; b/
    # has only 5 files. a/ must not stop at half the budget while b/'s share
    # goes unused.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").mkdir()
    for index in range(200):
        (tmp_path / "a" / f"junk{index:03d}.txt").write_text("no match\n")
    (tmp_path / "a" / "zz.pem").write_text("TOKEN=synthetic\n")
    (tmp_path / "b").mkdir()
    for index in range(5):
        (tmp_path / "b" / f"junk{index}.txt").write_text("no match\n")

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )
    found = _find_secret_path_in_cmd("grep -r TOKEN */")
    assert found is not None and found.endswith("zz.pem")


@pytest.mark.parametrize("secret_at", [None, 0, 3999])
def test_many_redirects_and_repeated_words_are_checked_in_linear_time(
    tmp_path: Path, secret_at: int | None
) -> None:
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "prod.env").write_text("TOKEN=synthetic\n", encoding="utf-8")
    (tmp_path / "notes").symlink_to("s/prod.env")
    words = [">/dev/null word"] * 4000
    if secret_at is not None:
        words[secret_at] = ">/dev/null notes"

    start = time.perf_counter()
    found = _find_secret_path_in_cmd("cat " + " ".join(words), tmp_path)

    assert time.perf_counter() - start < 5
    assert (found is not None) == (secret_at is not None)


def _sort_listings(monkeypatch: pytest.MonkeyPatch) -> None:
    """List folders by name, so a result depends on the share and not on the order."""
    from gptme.hooks import _secret_reach

    real_scandir = os.scandir

    class OrderedScan:
        def __init__(self, path):
            with real_scandir(path) as entries:
                self.entries = iter(sorted(entries, key=lambda entry: entry.name))

        def __enter__(self):
            return self.entries

        def __exit__(self, *_args):
            pass

    monkeypatch.setattr(
        _secret_reach, "os", SimpleNamespace(**{**vars(os), "scandir": OrderedScan})
    )


def test_dot_folders_do_not_starve_a_named_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # `grep -r TOKEN .*` stands for `. .. .secrets`. `.` and `..` are the
    # folder the hidden names were listed from and its parent, so as peer
    # shares they spend the entry budget on the same tree twice and leave the
    # named folder unscanned: the secret went unreported.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "home").mkdir()
    for index in range(10):
        (tmp_path / "home" / f"p{index:02d}.txt").write_text("no match\n")
    work = tmp_path / "home" / "work"
    work.mkdir()
    for index in range(10):
        (work / f"a{index:02d}.txt").write_text("no match\n")
    hidden = work / ".secrets"
    hidden.mkdir()
    for index in range(5):
        (hidden / f"junk{index:02d}.txt").write_text("no match\n")
    (hidden / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.chdir(work)
    monkeypatch.setattr(_secret_reach, "_LIMIT", 12)

    _sort_listings(monkeypatch)
    found = _find_secret_path_in_cmd("grep -r TOKEN .*")
    assert found is not None and found.endswith("zz.pem")


@pytest.mark.parametrize("named_count", [1, 3])
def test_named_matches_and_dot_folders_have_separate_scan_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named_count: int
) -> None:
    from gptme.guards._secret_reach import _Budget
    from gptme.hooks import _secret_reach

    monkeypatch.chdir(tmp_path)
    named = [f".folder{index}" for index in range(named_count)]
    for name in named:
        (tmp_path / name).mkdir()
    monkeypatch.setattr(_secret_reach, "_LIMIT", 120)
    allocations: dict[str, int] = {}

    def expand(*_args: object, **_kwargs: object) -> Iterator[str]:
        return iter(f"./{name}" for name in [".", "..", *named])

    def consume(path: str, *, budget: _Budget, **_kwargs: object) -> None:
        # Exercise only allocation, with no file reads or secret material.
        allocations[path] = budget.remaining
        budget.remaining = 0

    monkeypatch.setattr(_secret_reach, "_expand", expand)
    monkeypatch.setattr(_secret_reach, "_check_reader_path", consume)
    assert _find_secret_path_in_cmd("grep -r TODO .*") is None
    # Every scan uses all it gets, and still neither side takes from the other.
    assert allocations == {
        "./.": 60,
        "./..": 60,
        **{f"./{name}": 120 // named_count for name in named},
    }


def test_paths_through_dot_folders_do_not_starve_a_named_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `.*/*` also gives every folder here (`./a0`) and beside it (`../b0`).
    work = tmp_path / "work"
    deep = work / ".hidden" / "keys"
    deep.mkdir(parents=True)
    for index in range(4):
        for folder in (work / f"a{index}", tmp_path / f"b{index}"):
            folder.mkdir()
            for number in range(10):
                (folder / f"f{number}").write_text("no match\n")
    for number in range(8):
        (deep / f"f{number}").write_text("no match\n")
    (deep / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.chdir(work)
    from gptme.hooks import _secret_reach

    monkeypatch.setattr(_secret_reach, "_LIMIT", 24)
    _sort_listings(monkeypatch)
    found = _find_secret_path_in_cmd("grep -r TOKEN .*/*")
    assert found is not None and found.endswith("zz.pem")


def test_named_matches_do_not_starve_the_dot_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.hooks import _secret_reach

    # The other way round: crowded hidden folders (`.git`, `.venv`) must not use
    # up the entries for `.`, the only match that reaches the files beside them.
    work = tmp_path / "work"
    work.mkdir()
    for folder in (".git", ".venv"):
        (work / folder).mkdir()
        for index in range(40):
            (work / folder / f"o{index:02d}").write_text("no match\n")
    (work / "zz.pem").write_text("TOKEN=synthetic\n")
    monkeypatch.chdir(work)
    # `.` gets half: enough for its three entries, not for a quarter of a share.
    monkeypatch.setattr(_secret_reach, "_LIMIT", 12)
    _sort_listings(monkeypatch)
    found = _find_secret_path_in_cmd("grep -r TOKEN .*")
    assert found is not None and found.endswith("zz.pem")
