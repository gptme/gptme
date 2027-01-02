"""Tests for scripts/ci_shard_tests.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ci_shard_tests.py"
_SPEC = importlib.util.spec_from_file_location("ci_shard_tests", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ci_shard_tests = importlib.util.module_from_spec(_SPEC)
sys.modules["ci_shard_tests"] = ci_shard_tests
_SPEC.loader.exec_module(ci_shard_tests)


def test_discover_test_files_matches_pytest_rules_and_skips_ignored(
    tmp_path: Path,
) -> None:
    (tmp_path / "gptme" / "hooks" / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "output").mkdir(parents=True)
    (tmp_path / "tests" / "sub").mkdir(parents=True)
    (tmp_path / "scripts" / "Kokoro-82M").mkdir(parents=True)
    (tmp_path / "tests" / ".hidden").mkdir(parents=True)
    (tmp_path / "tests" / "__pycache__").mkdir(parents=True)

    # Should be discovered
    (tmp_path / "gptme" / "hooks" / "tests" / "test_hook.py").write_text(
        "def test_a(): pass\n"
    )
    (tmp_path / "tests" / "test_alpha.py").write_text("def test_b(): pass\n")
    (tmp_path / "tests" / "sub" / "beta_test.py").write_text("def test_c(): pass\n")
    (tmp_path / "scripts" / "test_tool.py").write_text("def test_d(): pass\n")

    # Should NOT be discovered
    (tmp_path / "gptme" / "module.py").write_text("def helper(): pass\n")
    (tmp_path / "tests" / "conftest.py").write_text("# fixtures\n")
    (tmp_path / "tests" / "output" / "test_artifact.py").write_text(
        "def test_ignored(): pass\n"
    )
    (tmp_path / "scripts" / "Kokoro-82M" / "test_vendor.py").write_text(
        "def test_ignored(): pass\n"
    )
    (tmp_path / "tests" / ".hidden" / "test_hidden.py").write_text(
        "def test_ignored(): pass\n"
    )
    (tmp_path / "tests" / "__pycache__" / "test_cached.py").write_text(
        "def test_ignored(): pass\n"
    )

    discovered = ci_shard_tests.discover_test_files(
        ("gptme", "tests", "scripts"), base_dir=tmp_path
    )
    assert discovered == [
        "gptme/hooks/tests/test_hook.py",
        "scripts/test_tool.py",
        "tests/sub/beta_test.py",
        "tests/test_alpha.py",
    ]


def test_analyze_file_counts_fast_slow_and_parametrize(tmp_path: Path) -> None:
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        """
import pytest

def test_simple():
    pass

@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x):
    pass

@pytest.mark.slow
def test_slow_one():
    pass

@pytest.mark.slow
class TestSlowGroup:
    async def test_a(self):
        pass

    @pytest.mark.parametrize("y", ["a", "b"])
    def test_b(self, y):
        pass
"""
    )

    fw = ci_shard_tests.analyze_file("test_sample.py", base_dir=tmp_path)
    assert fw.fast_cases == 4  # 1 + 3
    assert fw.slow_cases == 4  # 1 + 1 + 2
    assert fw.module_slow is False
    assert fw.weight(include_slow=True) > fw.weight(include_slow=False)


def test_analyze_file_module_slow_mark(tmp_path: Path) -> None:
    test_file = tmp_path / "test_all_slow.py"
    test_file.write_text(
        """
import pytest

pytestmark = [pytest.mark.slow]

def test_one():
    pass

def test_two():
    pass
"""
    )

    fw = ci_shard_tests.analyze_file("test_all_slow.py", base_dir=tmp_path)
    assert fw.module_slow is True
    assert fw.fast_cases == 0
    assert fw.slow_cases == 2
    assert fw.weight(include_slow=False) == 1
    assert fw.weight(include_slow=True) >= 2 * ci_shard_tests.SLOW_CASE_WEIGHT


def test_partition_files_is_complete_disjoint_and_deterministic() -> None:
    weights = [
        ci_shard_tests.FileWeight(
            path=f"tests/test_{i:03d}.py",
            fast_cases=(i * 7) % 30 + 1,
            slow_cases=(i * 3) % 5,
            size_bytes=500 + i * 100,
            module_slow=False,
        )
        for i in range(40)
    ]

    shards_a = ci_shard_tests.partition_files(weights, total_shards=4)
    shards_b = ci_shard_tests.partition_files(weights, total_shards=4)
    assert shards_a == shards_b

    all_assigned = [p for shard in shards_a for p in shard]
    expected = sorted(fw.path for fw in weights)
    assert sorted(all_assigned) == expected
    assert len(all_assigned) == len(set(all_assigned)) == len(expected)
    assert all(len(shard) > 0 for shard in shards_a)


def test_partition_files_respects_reserve_headroom() -> None:
    weights = [
        ci_shard_tests.FileWeight(
            path=f"tests/test_{i:02d}.py",
            fast_cases=10,
            slow_cases=0,
            size_bytes=1000,
            module_slow=False,
        )
        for i in range(20)
    ]

    shards = ci_shard_tests.partition_files(weights, total_shards=4, reserves={1: 0.15})
    # Shard 1 has 15% pre-loaded headroom, so it should receive fewer test files
    # than the other shards while still partitioning all 20 files cleanly.
    assert len(shards[0]) < min(len(shards[1]), len(shards[2]), len(shards[3]))
    assert sum(len(s) for s in shards) == 20


def test_partition_files_validation_errors() -> None:
    weights = [
        ci_shard_tests.FileWeight("tests/test_a.py", 1, 0, 100, False),
    ]
    with pytest.raises(ValueError, match="total_shards"):
        ci_shard_tests.partition_files(weights, total_shards=0)
    with pytest.raises(ValueError, match="out of range"):
        ci_shard_tests.partition_files(weights, total_shards=2, reserves={3: 0.1})
    with pytest.raises(ValueError, match="reserve fraction"):
        ci_shard_tests.partition_files(weights, total_shards=2, reserves={1: -0.1})


def test_repo_discovery_includes_gptme_hooks_and_tests_and_complete_partition() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    files = ci_shard_tests.discover_test_files(base_dir=repo_root)
    assert any(p.startswith("gptme/hooks/tests/") for p in files)
    assert any(p.startswith("tests/") for p in files)

    # Analyze a small slice for AST parsing coverage and partition the full
    # discovered file set so the unit test stays well under the 1s fast budget.
    analyzed = [ci_shard_tests.analyze_file(p, base_dir=repo_root) for p in files[:10]]
    assert all(fw.weight(include_slow=False) >= 1 for fw in analyzed)

    weights = [
        ci_shard_tests.FileWeight(
            path=p,
            fast_cases=i % 25 + 1,
            slow_cases=i % 4,
            size_bytes=1000 + (i % 50) * 100,
            module_slow=False,
        )
        for i, p in enumerate(files)
    ]
    for total in (2, 4):
        for include_slow in (False, True):
            shards = ci_shard_tests.partition_files(
                weights, total_shards=total, include_slow=include_slow
            )
            flat = [p for s in shards for p in s]
            assert len(flat) == len(files)
            assert set(flat) == set(files)


def test_cli_summary_and_shard_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "tests").mkdir()
    for i in range(6):
        (tmp_path / "tests" / f"test_{i}.py").write_text("def test_x(): pass\n")
    monkeypatch.chdir(tmp_path)

    rc = ci_shard_tests.main(["--total", "2", "--summary", "--roots", "tests"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "shard 1/2:" in out
    assert "shard 2/2:" in out

    collected: list[str] = []
    for shard in (1, 2):
        rc = ci_shard_tests.main(
            ["--shard", str(shard), "--total", "2", "--roots", "tests"]
        )
        assert rc == 0
        collected.extend(capsys.readouterr().out.splitlines())

    assert sorted(collected) == [f"tests/test_{i}.py" for i in range(6)]


def test_only_restricts_sharding_to_listed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "tests").mkdir()
    for name in ("test_a.py", "test_b.py", "test_c.py"):
        (tmp_path / "tests" / name).write_text("def test_x():\n    pass\n")
    (tmp_path / "selected.txt").write_text("tests/test_a.py\ntests/test_c.py\n")
    monkeypatch.chdir(tmp_path)
    args = ["--shard", "1", "--total", "1", "--roots", "tests"]
    assert ci_shard_tests.main([*args, "--only", "selected.txt"]) == 0
    assert capsys.readouterr().out == "tests/test_a.py\ntests/test_c.py\n"


def test_discover_perf_test_files_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_decorator.py").write_text(
        "import pytest\n@pytest.mark.perf\ndef test_a(): pass\n"
    )
    (tmp_path / "tests" / "test_module_mark.py").write_text(
        "import pytest\npytestmark = pytest.mark.perf\ndef test_b(): pass\n"
    )
    (tmp_path / "tests" / "test_plain.py").write_text(
        "def test_c():\n    # mentions perf in comment only\n    pass\n"
    )
    monkeypatch.chdir(tmp_path)

    assert ci_shard_tests.discover_perf_test_files(("tests",), base_dir=tmp_path) == [
        "tests/test_decorator.py",
        "tests/test_module_mark.py",
    ]
    assert (
        ci_shard_tests.main(["--perf-files", "--roots", "tests", "--format", "space"])
        == 0
    )
    assert (
        capsys.readouterr().out == "tests/test_decorator.py tests/test_module_mark.py\n"
    )


def test_repo_perf_files_match_pytest_marker() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    perf_files = ci_shard_tests.discover_perf_test_files(("tests",), base_dir=repo_root)
    assert "tests/test_perf.py" in perf_files
    assert "tests/test_perf_tui.py" in perf_files
    assert "tests/test_mcp_load_preview.py" in perf_files
    assert len(perf_files) < 20
