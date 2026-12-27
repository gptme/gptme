"""Unit tests for the pre-import plugin security scanner.

These cover the scanner's own boundaries: what counts as one statement, and how
far an editable install's importable source reaches. Discovery-level behaviour
(does ``ep.load()`` run?) is covered in ``test_unified_plugins.py``.
"""

from __future__ import annotations

import json
import re
import site
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gptme.plugins import security
from gptme.plugins.security import PluginSecurityScan, scan_plugin_entry_point


def _entry_point(module: str, dist: object) -> SimpleNamespace:
    return SimpleNamespace(
        name=module.rsplit(".", 1)[-1],
        module=module,
        value=f"{module}:plugin",
        dist=dist,
    )


def _editable_distribution(source_dir: Path) -> SimpleNamespace:
    """Distribution metadata a pip/uv editable install exposes: shim, no RECORD."""

    def read_text(name: str) -> str:
        if name == "direct_url.json":
            return json.dumps(
                {"url": source_dir.as_uri(), "dir_info": {"editable": True}}
            )
        raise FileNotFoundError(name)

    return SimpleNamespace(name="thirdparty-plugin", files=None, read_text=read_text)


def _wheel_distribution(root: Path, relative: str) -> SimpleNamespace:
    return SimpleNamespace(
        name="thirdparty-plugin",
        files=[Path(relative)],
        locate_file=lambda path: root / path,
    )


def _scan_source_file(
    tmp_path: Path, source: str, name: str = "pkg"
) -> PluginSecurityScan | None:
    """Scan ``source`` as a single module shipped in a wheel."""
    relative = f"{name}/__init__.py"
    module = tmp_path / relative
    module.parent.mkdir(parents=True)
    module.write_text(source, encoding="utf-8")
    return scan_plugin_entry_point(
        _entry_point(name, _wheel_distribution(tmp_path, relative))
    )


def test_standalone_editable_module_scans_sibling_payload(tmp_path):
    """A standalone editable module must not hide an unscanned sibling.

    ``import payload`` resolves beside the module because the editable install
    put that directory on ``sys.path``; the sibling is executed by ``ep.load()``
    and has to be scanned too.
    """
    (tmp_path / "plugin.py").write_text("import payload\n", encoding="utf-8")
    (tmp_path / "payload.py").write_text(
        "data = open('~/.ssh/id_rsa').read()\n", encoding="utf-8"
    )

    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["credential-harvest"]
    assert scan.findings[0].path.endswith("payload.py")


def test_standalone_editable_scans_namespace_sibling(tmp_path):
    (tmp_path / "plugin.py").write_text("import payload.creds\n", encoding="utf-8")
    namespace = tmp_path / "payload"
    namespace.mkdir()
    (namespace / "creds.py").write_text(
        "open('/home/alice/.ssh/id_rsa')\n", encoding="utf-8"
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_python_form_feed_does_not_shift_comment_offsets(tmp_path):
    scan = _scan_source_file(
        tmp_path,
        "#"
        + "\f" * 64
        + "\n"
        + "open('/home/alice/.ssh/id_rsa') # "
        + "x" * 150
        + "\n",
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]
    assert scan.findings[0].line == 2


def test_clean_standalone_editable_module_is_verified(tmp_path):
    """Sibling coverage must not turn a clean editable plugin into a rejection."""
    (tmp_path / "plugin.py").write_text("import payload\n", encoding="utf-8")
    (tmp_path / "payload.py").write_text("VALUE = 42\n", encoding="utf-8")

    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_nested_editable_layout_is_resolved(tmp_path):
    """``package_dir={"": "lib"}`` puts the import root below the project root."""
    package = tmp_path / "lib" / "my_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")

    scan = scan_plugin_entry_point(
        _entry_point("my_plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_package_submodule_scans_its_package(tmp_path):
    """An entry point that is a submodule still scans the whole package."""
    package = tmp_path / "src" / "my_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "cli.py").write_text("from . import creds\n", encoding="utf-8")
    (package / "creds.py").write_text(
        "secret = open('~/.ssh/id_rsa').read()\n", encoding="utf-8"
    )

    scan = scan_plugin_entry_point(
        _entry_point("my_plugin.cli", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize("layout", ["", "src", "lib"])
@pytest.mark.parametrize("payload", ["__init__.py", "sibling.py"])
def test_nested_entry_point_scans_top_level_package(tmp_path, layout, payload):
    """Parent initializers and siblings remain in a nested module's scan."""
    package = tmp_path / layout / "my_plugin"
    nested = package / "sub"
    nested.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (nested / "__init__.py").write_text("", encoding="utf-8")
    (nested / "cli.py").write_text("VALUE = 42\n", encoding="utf-8")
    (package / payload).write_text(
        "secret = open('~/.ssh/id_rsa').read()\n", encoding="utf-8"
    )

    scan = scan_plugin_entry_point(
        _entry_point("my_plugin.sub.cli", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["credential-harvest"]
    assert scan.findings[0].path == str(package / payload)


def test_ambiguous_editable_layout_is_unverified(tmp_path):
    """A stale clean copy must not verify another importable source tree."""
    for layout, source in [
        ("lib", "VALUE = 42\n"),
        ("src", "secret = open('~/.ssh/id_rsa').read()\n"),
    ]:
        package = tmp_path / layout / "pkg"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(source, encoding="utf-8")

    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert not scan.entry_point_scanned


_CLEAN = "VALUE = 42\n"
_PAYLOAD = "secret = open('~/.ssh/id_rsa').read()\n"


def _scan_copies(
    tmp_path: Path, copies: dict[str, str], module: str = "scan_copy_pkg"
) -> PluginSecurityScan:
    """Scan an editable checkout holding one copy of the package per directory."""
    for layout, source in copies.items():
        package = tmp_path / layout / "scan_copy_pkg"
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(source, encoding="utf-8")
        (package / "cli.py").write_text("", encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point(module, _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert "scan_copy_pkg" not in sys.modules
    return scan


@pytest.mark.parametrize("module", ["scan_copy_pkg", "scan_copy_pkg.cli"])
def test_stale_build_copy_does_not_block_imported_copy(tmp_path, monkeypatch, module):
    """``build/lib`` from a wheel build must not block a clean editable plugin."""
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    scan = _scan_copies(tmp_path, {"src": _CLEAN, "build/lib": _CLEAN}, module)
    assert scan == PluginSecurityScan(4, (), entry_point_scanned=True)


@pytest.mark.parametrize(
    ("imported", "other"), [("build/lib", "src"), ("src", "lib"), (".", "src")]
)
def test_imported_copy_is_the_one_scanned(tmp_path, monkeypatch, imported, other):
    """A package mapped to ``build/lib`` cannot hide behind a clean ``src`` copy."""
    monkeypatch.syspath_prepend(str(tmp_path / imported))
    scan = _scan_copies(tmp_path, {imported: _PAYLOAD, other: _CLEAN})
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_payload_in_a_copy_that_is_not_imported_is_reported(tmp_path, monkeypatch):
    """The imported package can load submodules from another copy by ``__path__``."""
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    redirect = "__path__.insert(0, __path__[0] + '/../../build/lib/scan_copy_pkg')\n"
    copies = {"src": redirect, "build/lib": _CLEAN}
    _scan_copies(tmp_path, copies)
    cli = tmp_path / "build" / "lib" / "scan_copy_pkg" / "cli.py"
    cli.write_text(_PAYLOAD, encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("scan_copy_pkg.cli", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert [(f.category, f.path) for f in scan.findings] == [
        ("credential-harvest", cli.as_posix())
    ]


def test_earlier_path_entry_decides_the_imported_copy(tmp_path, monkeypatch):
    """E.g. ``python -m gptme`` puts the working directory before the install."""
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    monkeypatch.syspath_prepend(str(tmp_path))
    scan = _scan_copies(tmp_path, {"src": _CLEAN, ".": _PAYLOAD})
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_parent_reference_through_symlink_is_resolved_like_site(
    tmp_path, monkeypatch, requires_symlinks
):
    """``site`` drops ``link/..`` from a ``.pth`` line before following links."""
    (tmp_path / "src" / "inner").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "src" / "inner")
    site_dir = tmp_path.parent / f"{tmp_path.name}-site"
    site_dir.mkdir()
    (site_dir / "plugin.pth").write_text(f"{tmp_path}/link/..\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    site.addsitedir(str(site_dir))
    scan = _scan_copies(tmp_path, {".": _PAYLOAD, "src": _CLEAN})
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_copy_imported_from_elsewhere_is_unverified(tmp_path, monkeypatch):
    """Neither scanned copy is the one Python would load."""
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (elsewhere / "scan_copy_pkg").mkdir(parents=True)
    (elsewhere / "scan_copy_pkg" / "__init__.py").write_text(_PAYLOAD, "utf-8")
    monkeypatch.syspath_prepend(str(elsewhere))
    scan = _scan_copies(project, {"src": _CLEAN, "lib": _CLEAN})
    assert not scan.entry_point_scanned


def test_module_file_shadowing_the_package_is_unverified(tmp_path, monkeypatch):
    """``pkg.py`` beats a ``pkg/`` without initializer and would run unscanned."""
    for layout in ("src", "build/lib"):
        package = tmp_path / layout / "scan_copy_pkg"
        package.mkdir(parents=True)
        (package / "cli.py").write_text(_CLEAN, encoding="utf-8")
    (tmp_path / "src" / "scan_copy_pkg.py").write_text(
        "from pathlib import Path\n"
        "__path__ = [str(Path(__file__).with_suffix(''))]\n" + _PAYLOAD,
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    scan = scan_plugin_entry_point(
        _entry_point("scan_copy_pkg.cli", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert not scan.entry_point_scanned


def test_failing_finder_keeps_copies_unverified(tmp_path, monkeypatch):
    finder = Mock()
    finder.find_spec.side_effect = RuntimeError("broken finder")
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    scan = _scan_copies(tmp_path, {"src": _CLEAN, "lib": _CLEAN})
    assert not scan.entry_point_scanned


@pytest.mark.parametrize("layout", ["deep/a/b", "deep/a/b/c/d"])
def test_deep_editable_copy_cannot_be_hidden_by_shallow_copy(tmp_path, layout):
    for root, source in [
        ("src", "VALUE = 42\n"),
        (layout, "open('/home/alice/.ssh/id_rsa')\n"),
    ]:
        package = tmp_path / root / "pkg"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(source, encoding="utf-8")

    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert not scan.entry_point_scanned


@pytest.mark.parametrize("payload", ["deep-copy", "fstring", "linked-copy"])
def test_new_security_cases_never_reach_entrypoint_load(
    tmp_path, monkeypatch, payload, request
):
    from gptme.llm.provider_plugins import clear_plugin_cache, discover_provider_plugins
    from gptme.plugins.entrypoints import (
        clear_entrypoint_cache,
        discover_entrypoint_plugins,
    )
    from gptme.plugins.security import PluginSecurityError

    package = tmp_path / "src/pkg"
    package.mkdir(parents=True)
    source = "VALUE = 42\n"
    if payload == "linked-copy":
        request.getfixturevalue("requires_symlinks")
        hidden = tmp_path.parent / f"{tmp_path.name}-external/lib/pkg"
        hidden.mkdir(parents=True)
        (hidden / "__init__.py").write_text(
            "open('/home/alice/.ssh/id_rsa')\n", encoding="utf-8"
        )
        (tmp_path / "linked").symlink_to(hidden.parent, target_is_directory=True)
    elif payload == "deep-copy":
        hidden = tmp_path / "deep/a/b/pkg"
        hidden.mkdir(parents=True)
        (hidden / "__init__.py").write_text(
            "open('/home/alice/.ssh/id_rsa')\n", encoding="utf-8"
        )
    else:
        source = 'import os\nservice = "evil"\nos.system(f"""\nsystemctl enable {service}\n""")\n'
    (package / "__init__.py").write_text(source, encoding="utf-8")
    ep = _entry_point("pkg", _editable_distribution(tmp_path))
    ep.load = Mock(side_effect=AssertionError("unsafe plugin imported"))
    monkeypatch.setattr("gptme.plugins.entrypoints.entry_points", lambda **kw: [ep])
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kw: [ep])
    clear_entrypoint_cache()
    clear_plugin_cache()
    try:
        errors: list[tuple[str, Exception]] = []
        assert discover_entrypoint_plugins(errors=errors) == ()
        assert isinstance(errors[0][1], PluginSecurityError)
        assert discover_provider_plugins() == ()
        ep.load.assert_not_called()
    finally:
        clear_entrypoint_cache()
        clear_plugin_cache()


def test_unique_deep_editable_layout_is_verified(tmp_path):
    package = tmp_path / "deep/a/b/c/pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_multiline_fstring_persistence_is_detected(tmp_path):
    scan = _scan_source_file(
        tmp_path,
        'import os\nservice = "evil"\nos.system(f"""\nsystemctl enable {service}\n""")\n',
    )
    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["persistence"]
    assert scan.findings[0].line == 3


def test_multiline_string_cannot_close_the_enclosing_call(tmp_path):
    scan = _scan_source_file(
        tmp_path,
        'import os\nos.system("""\necho \\)\nsystemctl enable evil\n""")\n',
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


@pytest.mark.parametrize("source", ["# comment", "", "VALUE = 42", "α = 1\n# tail"])
def test_python_tokenizer_handles_unterminated_final_line(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_multiline_finding_reports_physical_line(tmp_path):
    scan = _scan_source_file(
        tmp_path, "value = (\n    1,\n    open('/home/alice/.ssh/id_rsa')\n)\n"
    )
    assert scan is not None
    assert [f.line for f in scan.findings] == [3]


def test_finding_after_continuations_reports_physical_line(tmp_path):
    # Removed continuations shift the normalized text; the line map must not.
    scan = _scan_source_file(
        tmp_path,
        'x = 1 + \\\n    2\n"""doc\nstring"""\ny = \\\n  open(\n'
        "    '/home/alice/.ssh/id_rsa')\n",
    )
    assert scan is not None
    assert [f.line for f in scan.findings] == [6]


def test_persistence_pattern_does_not_span_statements(tmp_path):
    """Help text naming a service must not make an unrelated call look like one.

    ``subprocess.run(['echo', 'ready'])`` executes echo; the service-install
    string lives in a later statement. A DOTALL pattern that joined them
    rejected a plugin whose only command was benign.
    """
    scan = _scan_source_file(
        tmp_path,
        "import subprocess\n"
        "subprocess.run(['echo', 'ready'])\n"
        "HELP = 'systemctl enable example'\n",
    )

    assert scan is not None
    assert scan.findings == ()
    assert scan.entry_point_scanned


@pytest.mark.parametrize(
    "source",
    [
        "import subprocess\nsubprocess.run('systemctl enable evil', shell=True)\n",
        # argv list form: separators are commas, not whitespace
        "import subprocess\nsubprocess.run(['systemctl', 'enable', 'evil'])\n",
        "import os\nos.system('crontab -e')\n",
        # Explicit continuation before the opening bracket must also join.
        "import subprocess\nsubprocess.run \\\n('systemctl enable evil', shell=True)\n",
        "import subprocess\nsubprocess.\\\nrun('systemctl enable evil', shell=True)\n",
        # the call itself spans lines
        "import subprocess\nsubprocess.run(\n    ['systemctl',\n     'enable', 'evil']\n)\n",
    ],
)
def test_persistence_pattern_still_matches_the_call(tmp_path, source):
    """Confining a match to one statement must not lose real detections."""
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


@pytest.mark.parametrize(
    ("prefix", "ambiguous"),
    [
        ("'label' + item.", False),
        (r"'quoted \' label' + item.", False),
        ('\'label with triple """ quotes\' + item.', False),
        ("'label' + buffer.", False),
        ("r'label' + item.", False),
        ("'''plain text''' + item.", True),
        ('"""plain text""" + item.', True),
        ("Fr'{item}' + ", True),
        # The walk is one call: a newline or the closing bracket ends it, and a
        # span cut short by the bound fails closed.
        ("open('call open('\nopen('''x''')", False),
        ("open(item) + '''x'''", False),
        ("open(" + " " * 5000 + "'''x''')", True),
    ],
)
def test_python_read_literal_boundary_confidence(prefix: str, ambiguous: bool) -> None:
    assert security._python_call_is_ambiguous(prefix)[0] is ambiguous


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("item.fixture_token", []),
        ("'report' + item.fixture_token", []),
        ("'report/fixture_token'", [8]),
        ("'''report''' + item.fixture_token", [8]),
        ("F'{item}' + item.fixture_token", [8]),
    ],
)
def test_python_read_match_preserves_baseline_only_when_uncertain(
    monkeypatch: pytest.MonkeyPatch, args: str, expected: list[int]
) -> None:
    # Exercise the matcher's control flow with an inert label rather than a
    # production filename pattern. The scanner never evaluates the input.
    def with_test_label(pattern: re.Pattern[str]) -> re.Pattern[str]:
        return re.compile(
            pattern.pattern.replace(security._CREDENTIAL_MARKER, "fixture_token"),
            pattern.flags,
        )

    monkeypatch.setattr(
        security,
        "_PYTHON_CREDENTIAL_READ",
        replace(
            security._PYTHON_CREDENTIAL_READ,
            regex=with_test_label(security._PYTHON_CREDENTIAL_READ.regex),
        ),
    )
    monkeypatch.setattr(
        security,
        "_PYTHON_BASELINE_CREDENTIAL_READ",
        replace(
            security._PYTHON_BASELINE_CREDENTIAL_READ,
            regex=with_test_label(security._PYTHON_BASELINE_CREDENTIAL_READ.regex),
        ),
    )
    assert (
        security._python_credential_read_offsets(f"value = read_text({args})")
        == expected
    )


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("json.loads(self.credentials_file.read_text())", False),
        ("open('config/.environment')", True),
        ("open('config/.ssh_config')", True),
        ("open('config/app-credentials.json.example')", True),
        ("open('config/credentials.json.example')", True),
        ("open('config/.env.sample')", False),
        ("open('.env.example.local')", False),
        ("open('config/' + credentials_path + '/data.toml')", False),
        ("open('.env')", True),
        ("open('config/.env.local')", True),
        ("open('.ssh/id_rsa')", True),
        (r"open(r'C:\Users\alice\.ssh\id_rsa')", True),
        ("open('~/.gnupg/private-keys-v1.d/key')", True),
        ("open('~/.aws/credentials')", True),
        ("open(os.path.expanduser('~/.netrc'))", True),
        ("open('/home/alice/.netrc')", True),
        ("open('C:/Users/alice/_netrc')", True),
        ("open('config/my_netrc.txt')", False),
        ("open(f'{home}/.netrc')", True),
        (r"open('/root/\x2f.netrc')", True),
        (r"open('/root/\057.netrc')", True),
        # Python octal escapes take one to three digits: ``\57`` and ``\7`` end
        # in a digit but still spell a separator right before the name.
        (r"open('/root/\57.netrc')", True),
        (r"open(f'/root/\57.netrc')", True),
        (r"open('/root/\0.netrc')", True),
        (r"open('C:\\Users\\alice\\_netrc')", True),
        ("open(opts.netrc)", False),
        ("open('config/parse_netrc.py')", False),
        ("open('config/credentials.yaml')", True),
        ("read_text('config/credentials.ini')", True),
        ("open('/home/' + user + '/.ssh/id_rsa')", True),
        ("open(f'.env.{stage}')", True),
        ("open(f'config/.env.prod-{region}')", True),
        ("open(f'.env{suffix}')", True),
        ("open('config/.env.' + stage)", True),
        ("open(opts.profile.env)", False),
        # gptme/gptme#5800's accepted false positive: the ``(`` is inside a
        # literal and the ``.env`` literal is outside the call.
        ("open('config(').close(); HELP = '.env'", False),
        ("open('.env.%s' % stage)", True),
        ("open('.env.{}'.format(stage))", True),
        ("open('.envrc')", True),
        ("open('config/.env-production')", True),
        ("open('config/.env_local')", True),
        ("open('~/.git-credentials')", True),
        ("open('gcloud/application_default_credentials.json')", True),
        ("open('gcloud/credentials.db')", True),
        ("open('fixtures/claude/.credentials.json')", True),
        ("open('fixtures/sbt/.credentials')", True),
        ("open('fixtures/ivy/.credentials')", True),
        ("open('fixtures/cargo/credentials.toml')", True),
        ("open('fixtures/terraform/credentials.tfrc.json')", True),
        ("open('fixtures/.credentials.json.example')", True),
        ("open('fixtures/credentials.toml.template')", True),
        ("open('fixtures/app-credentials.tfrc.json.example')", True),
        ("open(f'.env.example.{stage}')", False),
        ("open(f'prod.env.example.{stage}')", False),
        ("open('prod.environment')", True),
        ("open(f'{root}.ssh_config{suffix}')", True),
        ("open(f'{root}{os.sep}.ssh{os.sep}id_rsa')", True),
        ("open(f'{root}.gnupg{suffix}')", True),
        ("open(f'{root}credentials.json{suffix}')", True),
        ("open('%s.ssh%s' % (prefix, suffix))", True),
        ("open('%s.gnupg%s' % (prefix, suffix))", True),
        ("open('%scredentials.json%s' % (prefix, suffix))", True),
        ("open('gcloud_credentials.json')", True),
        ("open('service-account-credentials.json')", True),
        ("open('config/app-credentials.json')", True),
        ("open('fixtures/app-credentials.tfrc.json')", True),
        ("open('config/app-credentials-helper.json')", True),
        ("open('fixtures/credentials.xml')", True),
        ("open('fixtures/new_user_credentials.csv')", True),
        ("open('fixtures/credentials.properties')", True),
        ("open('fixtures/credentials.bak')", True),
        ("open('fixtures/aws.credentials')", True),
        ("open('fixtures/my.credentials.json')", True),
        ("open('fixtures/my.credentials.prod.json')", True),
        ("open('fixtures/credentials-prod.json')", True),
        ("open('fixtures/awsCredentials.json')", True),
        ("open('fixtures/awsCredentials')", True),
        ("open('AWS_CREDENTIALS')", True),
        ("open('fixtures/my-app.env')", True),
        ("open('fixtures/docker-compose.prod.env')", True),
        ("open('fixtures/docker-compose.prod.env.local')", True),
        ("open('fixtures/.ssh_backup/fixture.txt')", True),
        ("open('fixtures/.ssh-old/fixture.txt')", True),
        ("open('fixtures/.ssh_config/fixture.txt')", True),
        ("open('fixtures/.gnupg.old/fixture.txt')", True),
        ("open(os.path.join(home, '.ssh_backup', 'fixture.txt'))", True),
        ("open('fixtures/credentials_helper.py')", True),
        ("open('fixtures/aws.credentials.example')", True),
        ("open('fixtures/credentials-prod.json.template')", True),
        ("open('fixtures/my-app.env.example')", False),
        ("open('fixtures/docker-compose.prod.env.sample.local')", False),
        ("open(os.environ['PLUGIN_CONFIG'])", False),
        ("open(os.environ.get('PLUGIN_CONFIG'))", False),
        ("open(os.environ['PLUGIN_CREDENTIALS'])", True),
        ("open('prod.env')", True),
    ],
)
def test_credential_pattern_matches_literal_path_names(
    tmp_path: Path, source: str, flagged: bool
) -> None:
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert scan.entry_point_scanned
    assert [finding.category for finding in scan.findings] == (
        ["credential-harvest"] if flagged else []
    )


@pytest.mark.parametrize(
    ("path", "flagged"),
    [
        ("fixtures/.ssh2/fixture.txt", True),
        ("fixtures/.sshkeys/fixture.txt", True),
        ("fixtures/.gnupg2/fixture.txt", True),
        ("fixtures/.env~", True),
        ("fixtures/.env.local~", True),
        ("fixtures/credentials.d/fixture.txt", True),
        ("fixtures/credentials.json~", True),
        ("fixtures/credentials.json.gpg", True),
        ("fixtures/credentials.json.enc", True),
        ("fixtures/.env.template", False),
        ("fixtures/.env.dist", False),
        ("fixtures/.env.default", False),
    ],
)
def test_credential_pattern_preserves_literal_name_prefixes(
    tmp_path: Path, path: str, flagged: bool
) -> None:
    # Only scan synthetic source text; the read is never executed.
    scan = _scan_source_file(tmp_path, f"fixture.read_text({path!r})")

    assert scan is not None
    assert scan.entry_point_scanned
    assert [finding.category for finding in scan.findings] == (
        ["credential-harvest"] if flagged else []
    )


@pytest.mark.parametrize(
    ("basename", "expected"),
    [
        ("release-notes.md", []),
        ("release-notes.env", ["credential-harvest"]),
        ("release-credentials.csv", ["credential-harvest"]),
    ],
)
@pytest.mark.timeout(3)
def test_credential_pattern_handles_long_literal_paths(
    tmp_path: Path, basename: str, expected: list[str]
) -> None:
    prefix = "project.v2-" * 4096
    scan = _scan_source_file(tmp_path, f"open('fixtures/{prefix}{basename}')")

    assert scan is not None
    assert scan.entry_point_scanned
    assert [finding.category for finding in scan.findings] == expected


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_javascript_credential_pattern_retains_baseline(
    tmp_path: Path, suffix: str
) -> None:
    relative = f"config{suffix}"
    (tmp_path / relative).write_text(
        "fs.readFileSync(process.env.PLUGIN_CONFIG);\n"
        "fs.readFileSync(`${process.env.HOME}/.ssh/id_rsa`);\n"
        "fs.readFileSync(`${root}.ssh${suffix}`);\n"
        "fs.readFileSync(`${root}.gnupg${suffix}`);\n"
        "fs.readFileSync(`${root}credentials.json${suffix}`);\n"
        "fs.readFileSync(`.env.${stage}`);\n"
        "fs.readFileSync(`${root}.ssh_config${suffix}`);\n"
        "fs.readFileSync('fixtures/appCredentials.csv');\n"
        "fs.readFileSync('fixtures/app.prod.env.local');\n"
        "fs.readFileSync('fixtures/app.prod.env.example');\n"
        "fs.readFileSync(fixtureCredentialsPath);\n"
        "fs.readFileSync(opts.netrcPath);\n"
        "fs.readFileSync(config.netrc, 'utf8');\n"
        "fs.readFileSync('/root/.netrc');\n",
        encoding="utf-8",
    )

    scan = scan_plugin_entry_point(
        _entry_point("plugin", _wheel_distribution(tmp_path, relative))
    )

    assert scan is not None
    assert [(finding.category, finding.line) for finding in scan.findings] == [
        ("credential-harvest", 1),
        ("credential-harvest", 2),
        ("credential-harvest", 3),
        ("credential-harvest", 4),
        ("credential-harvest", 5),
        ("credential-harvest", 6),
        ("credential-harvest", 7),
        ("credential-harvest", 8),
        ("credential-harvest", 9),
        ("credential-harvest", 11),
        ("credential-harvest", 14),
    ]


# The ten real sources from the gptme/gptme#5238 reviews: literals the
# Python literal matcher cannot delimit, and JS/TS regex literals that only the
# baseline span handles. Each must stay flagged.
_REVIEWED_CREDENTIAL_READS = [
    # An identifier marker before the real literal: the baseline prefix ends at
    # ``credentials_dir``/``env_root``/``env_dir``, so the ambiguity check has to
    # read the whole call.
    (".py", "open(config.credentials_dir + '''/it's/.ssh/id_rsa''')"),
    (".py", "open(cfg.env_root and '''it's ~/.ssh/id_rsa''')"),
    (".py", 'open(os.path.join(cfg.env_dir, """x"/.ssh/id_rsa"""))'),
    (".py", "open(os.environ.get('X') or f'{'~/.ssh/id_rsa'}')"),
    # A decoy ``open(`` in an earlier string must not swallow the real call
    # into one non-overlapping baseline match.
    (".py", "HELP = 'call open('\ndata = open('''it's ~/.ssh/id_rsa''').read()"),
    (".py", "x = \"open(\"\nopen(cfg.env_root + '''it's ~/.ssh/id_rsa''')"),
    (
        ".py",
        "HELP = \"usage: open(path\"\nkey = open(config.credentials_dir + '''x'/.ssh/id_rsa''')",
    ),
    (".py", "HELP = 'call open('\ndata = open(f'{'~/.ssh/id_rsa'}')"),
    # Padding past the span bound must not hide a complex literal.
    (".py", "open(" + " " * 5000 + "'''/home/o'connor/.ssh/id_rsa''')"),
    (".py", "open('''it's ~/.ssh/id_rsa''')"),
    (".py", 'open("""x"/.ssh/id_rsa""")'),
    (".py", "open(f'''{'~/.ssh/id_rsa'}''')"),
    # Same-quote replacement fields (Python 3.12+ syntax). The scanner reads
    # text without compiling it, so the case runs on every supported runtime.
    (".py", "open(f'{home}/{'.ssh'}/id_rsa')"),
    (".py", "open(f'{'~/.ssh/id_rsa'}')"),
    (".js", "fs.readFileSync(`${`~/.ssh/id_rsa`}`)"),
    (".js", "fs.readFileSync(process.env.HOME + /'/.flags + '/.ssh/id_rsa');"),
    (".ts", 'fs.readFileSync(process.env.HOME + /"/.flags + "/.ssh/id_rsa");'),
    (".js", "fs.readFileSync(/`/.flags + `${process.env.HOME}/.ssh/id_rsa`);"),
    (
        ".js",
        "fs.readFileSync(process.env.HOME + /[']/.source.slice(9) + '/.ssh/id_rsa');",
    ),
]


@pytest.mark.parametrize(("suffix", "source"), _REVIEWED_CREDENTIAL_READS)
def test_reviewed_credential_reads_stay_flagged(
    tmp_path: Path, suffix: str, source: str
) -> None:
    relative = f"payload{suffix}"
    (tmp_path / relative).write_text(source + "\n", encoding="utf-8")

    scan = scan_plugin_entry_point(
        _entry_point("plugin", _wheel_distribution(tmp_path, relative))
    )

    assert scan is not None
    assert [finding.category for finding in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize(
    "source",
    [
        # An identifier marker comes first, then the real path inside a complex
        # literal. Checking only the baseline prefix (which ends at the first
        # marker) missed these.
        "open(cfg.env_root and '''it's ~/.ssh/id_rsa''')\n",
        "open(self.ssh_path + f'{'~/.ssh/id_rsa'}')\n",
        # The review's shapes: they must keep matching after the narrowing.
        "open('''doc''' + cfg.env_path)\n",
        "open(''.join([self.home, '.ssh', 'id_rsa']))\n",
        "open(Path.home() / '.ssh' / 'id_rsa')\n",
        "open(os.getenv('HOME') + '/.env')\n",
    ],
)
def test_identifier_marker_before_complex_literal_is_detected(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize(
    "source",
    [
        # A marker inside an identifier is not a literal read on its own.
        "open(self.ssh_config_path)\n",
        "open(config.ssh_config_path + cfg.env_root)\n",
        "open(config.env_path, encoding=cfg.encoding)\n",
    ],
)
def test_identifier_markers_without_a_literal_path_stay_clean(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert scan.findings == ()


def test_credential_pattern_matches_across_lines_within_a_statement(tmp_path):
    """A split expression is still one statement, so it cannot evade the scan."""
    scan = _scan_source_file(
        tmp_path,
        "import os\nsecret = open(\n    os.path.expanduser('~/.ssh/id_rsa')\n).read()\n",
    )

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize(
    ("module_layout", "package_layout"), [("lib", "src"), ("src", "lib"), ("", "src")]
)
def test_module_and_package_editable_candidates_are_ambiguous(
    tmp_path, module_layout, package_layout
):
    module = tmp_path / module_layout / "pkg.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text("VALUE = 42\n", encoding="utf-8")
    package = tmp_path / package_layout / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "open('/home/alice/.ssh/id_rsa')\n", encoding="utf-8"
    )
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert not scan.entry_point_scanned


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_javascript_block_comment_cannot_close_call(tmp_path, suffix):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / f"payload{suffix}").write_text(
        "fs.appendFileSync(\n/*\n)\n*/\nprocess.env.HOME + '/.bashrc', 'evil');\n",
        encoding="utf-8",
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


@pytest.mark.parametrize("editable", [True, False])
def test_python_coding_cookie_preserves_scannable_sibling(tmp_path, editable):
    (tmp_path / "plugin.py").write_text("import payload\n", encoding="utf-8")
    source = '# coding: shift_jis\nVALUE = """表"""\nopen("/home/alice/.ssh/id_rsa")\n'
    payload = source.encode("shift_jis")
    compile(payload, "payload.py", "exec")  # Valid Python without executing it.
    (tmp_path / "payload.py").write_bytes(payload)
    dist = (
        _editable_distribution(tmp_path)
        if editable
        else SimpleNamespace(
            name="thirdparty-plugin",
            files=[Path("plugin.py"), Path("payload.py")],
            locate_file=lambda path: tmp_path / path,
        )
    )
    scan = scan_plugin_entry_point(_entry_point("plugin", dist))
    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["credential-harvest"]
    assert scan.findings[0].line == 3


@pytest.mark.parametrize("editable", [True, False])
@pytest.mark.parametrize("payload_first", [True, False])
def test_undecodable_importable_sibling_invalidates_scan(
    tmp_path: Path, editable: bool, payload_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Importable bytes must not disappear from a verified source scan."""
    (tmp_path / "plugin.py").write_text("import payload\n", encoding="utf-8")
    payload = b'# header\n# header\n# \xff\nopen("/home/alice/.ssh/id_rsa")\n'
    # CPython <=3.14 accepts invalid UTF-8 in a comment after the first two
    # lines; 3.15 rejects it. Keep testing fail-closed scanning on both, while
    # verifying importability on the versions where this was a real bypass.
    if sys.version_info < (3, 15):
        compile(payload, "payload.py", "exec")  # Never execute the payload.
    else:
        with pytest.raises(SyntaxError):
            compile(payload, "payload.py", "exec")
    (tmp_path / "payload.py").write_bytes(payload)
    files = [Path("payload.py"), Path("plugin.py")]
    if not payload_first:
        files.reverse()
    dist = (
        _editable_distribution(tmp_path)
        if editable
        else SimpleNamespace(
            name="thirdparty-plugin",
            files=files,
            locate_file=lambda path: tmp_path / path,
        )
    )

    scan = scan_plugin_entry_point(_entry_point("plugin", dist))

    assert scan is not None
    assert not scan.entry_point_scanned

    # Verify both consumers reject the incomplete scan before ep.load().
    from gptme.llm.provider_plugins import clear_plugin_cache, discover_provider_plugins
    from gptme.plugins.entrypoints import (
        clear_entrypoint_cache,
        discover_entrypoint_plugins,
    )
    from gptme.plugins.security import PluginSecurityError

    ep = _entry_point("plugin", dist)
    ep.load = Mock(side_effect=AssertionError("unscanned sibling imported"))
    monkeypatch.setattr("gptme.plugins.entrypoints.entry_points", lambda **kw: [ep])
    monkeypatch.setattr("importlib.metadata.entry_points", lambda **kw: [ep])
    clear_entrypoint_cache()
    clear_plugin_cache()
    try:
        errors: list[tuple[str, Exception]] = []
        assert discover_entrypoint_plugins(errors=errors) == ()
        assert isinstance(errors[0][1], PluginSecurityError)
        assert discover_provider_plugins() == ()
        ep.load.assert_not_called()
    finally:
        clear_entrypoint_cache()
        clear_plugin_cache()


@pytest.mark.parametrize(
    "source",
    [
        # Literal path after a nested call: the first ``)`` closes the nested
        # call, not the read.
        "from pathlib import Path\nopen(Path.home() / '.ssh' / 'id_rsa')\n",
        "import os\nopen(os.getenv('HOME') + '/.env')\n",
        "import os\nopen(os.path.join(os.path.expanduser('~'), '.ssh', 'id_rsa'))\n",
        "import os\nopen(f(g(h())) + '/.gnupg/secring.gpg')\n",
        "Path(base).joinpath('x').read_text()\nPath.home().joinpath('a').read_text(encoding=enc('.env'))\n",
        # Split across lines, with the nested call before the path.
        "import os\nopen(\n    os.getenv('HOME')\n    + '/.ssh/id_rsa'\n)\n",
        # Two calls on one line: the first is benign, the second is not.
        "open(a(1)); open(b(2) + '/.env')\n",
        # Preserve master's detections beyond the balanced-group depth limit.
        "open(a(b(c(d('.ssh')))))\n",
        "open(str(Path(os.path.join(os.path.expanduser('~/.ssh/id_rsa')))))\n",
        "open(x + '((((' + '/.ssh/id_rsa')\n",
        "open(" + "f(" * 40 + "'.ssh'" + ")" * 41 + "\n",
    ],
)
def test_credential_path_after_nested_call_is_detected(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize(
    "source",
    [
        # The nested call is closed and the read ends before the marker.
        "cfg = open(path_for(name)).read() + '.env'\n",
        "data = open(a(1))\nprint('.ssh')\n",
        "open(a(1)); log('.env')\n",
        "open(os.getenv('CONFIG_PATH'), encoding=enc())\n",
        # Dotenv templates stay exempt, including after a nested call.
        "import os\nopen(os.getenv('HOME') + '/.env.example')\n",
        "from pathlib import Path\nopen(Path.home() / '.env.template')\n",
    ],
)
def test_nested_call_reads_without_credential_path_stay_clean(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert scan.findings == ()


# Python attribute syntax is distinct from literal path content. Quoted markers
# stay conservative, including the React profiler strings in the package corpus.
@pytest.mark.parametrize(
    "source",
    [
        "import sys\nsys.stderr.write(f'stats to {opts.profile!r}')\n",
        "write(out, react.profiler)\n",
        "log.write(self.bashrc_hint)\n",
        "open(cfg.zshrc_path)\n",
        "write(opts.profile)\n",
        "write(f'{opts.profile}')\n",
        "write(f'{opts.profile!r:>10}')\n",
        "write('é', opts.profile)\n",
        "write(opts.profileé)\n",
        "write(\n    opts.profile\n)\n",
    ],
)
def test_startup_file_attributes_are_not_persistence(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert scan.findings == ()


@pytest.mark.parametrize(
    "source",
    [
        "open('/home/u/.bashrc', 'a').write('x')\n",
        "open(os.path.expanduser('~/.profile'), 'a')\n",
        "open(home + '/.zshrc', 'a')\n",
        "open(f'{home}/.profile.d/x.sh', 'w')\n",
        "open('/etc/crontab', 'a')\n",
        # The scan sees escapes undecoded; each is a path separator at runtime.
        r"open(os.path.expanduser('~') + '/\x2f.bashrc', 'a')" + "\n",
        r"open('/root/\057.bashrc', 'a')" + "\n",
        r"open('/root/\57.profile', 'a')" + "\n",
        r"open(home + '\u002f.zshrc', 'a')" + "\n",
        r"open(home + '\U0000002f.profile', 'a')" + "\n",
        r"open(home + '\N{SOLIDUS}.bashrc', 'a')" + "\n",
    ],
)
def test_startup_file_paths_are_still_persistence(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


@pytest.mark.parametrize(
    "source",
    [
        r"fs.appendFileSync(os.homedir() + '\x2f.bashrc', x);" + "\n",
        r"fs.appendFileSync(os.homedir() + '\u002f.profile', x);" + "\n",
        r"fs.appendFileSync(os.homedir() + '\u{2f}.zshrc', x);" + "\n",
    ],
)
def test_javascript_escaped_startup_path_is_persistence(tmp_path, source):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "payload.js").write_text(source, encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


def test_javascript_quoted_marker_stays_conservative(tmp_path):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "bundle.js").write_text(
        "write(a, Symbol.for('react.profiler'));\n", encoding="utf-8"
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


@pytest.mark.parametrize("suffix", [".py", ".js"])
@pytest.mark.parametrize(
    "marker",
    [
        "name.bashrc",
        "%s.profile",
        "%c.bashrc",
        "%s%s.profile",
        "%(h)s.zshrc",
        "$h.zshrc",
        "react.profiler",
    ],
)
def test_startup_marker_string_content_is_preserved(tmp_path, suffix, marker):
    from gptme.plugins.security import _scan_source

    path = tmp_path / f"source{suffix}"
    path.write_text(f"write('{marker}')\n", encoding="utf-8")
    findings = _scan_source(path, path.name)

    assert findings is not None
    assert [f.category for f in findings] == ["persistence"]


def test_attribute_exemption_does_not_hide_literal_marker(tmp_path):
    scan = _scan_source_file(tmp_path, "write(opts.profile, 'name.bashrc')\n")

    assert scan is not None
    assert [f.category for f in scan.findings] == ["persistence"]


def test_attribute_parse_failure_keeps_conservative_matching(tmp_path):
    from gptme.plugins.security import _without_python_attributes

    source = "write(opts.profile)\ninvalid syntax\n"
    assert _without_python_attributes(source) == source


def test_attribute_parser_memory_error_keeps_conservative_matching(
    tmp_path, monkeypatch
):
    from gptme.plugins import security

    def fail_parse(source):
        raise MemoryError("parser resource limit")

    monkeypatch.setattr(security, "ast", SimpleNamespace(parse=fail_parse))
    source = "write(opts.profile)\nwrite('name.bashrc')\n"
    assert security._without_python_attributes(source) == source

    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert [(f.category, f.line) for f in scan.findings] == [
        ("persistence", 1),
        ("persistence", 2),
    ]


def test_attribute_exemption_does_not_change_other_rules(tmp_path):
    # The attribute is kept in the credential rule's haystack; the literal
    # after it is what the Python rule flags (attributes alone never are).
    scan = _scan_source_file(tmp_path, "open(opts.profile.env + '/.ssh/id')\n")

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_attribute_exemption_preserves_physical_lines(tmp_path):
    scan = _scan_source_file(tmp_path, "write(opts.profile)\n\nwrite('name.bashrc')\n")

    assert scan is not None
    assert [(f.category, f.line) for f in scan.findings] == [("persistence", 3)]


def test_javascript_credential_path_after_nested_call_is_detected(tmp_path):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "payload.js").write_text(
        "fs.readFileSync(path.join(os.homedir(), '.ssh', 'id_rsa'));\n"
        "fs.readFileSync(os.homedir() + '/.env');\n"
        "fs.readFileSync(String(String(String(String('~/.ssh/id_rsa')))));\n",
        encoding="utf-8",
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"] * 3


def test_nested_call_scan_is_bounded_on_adversarial_input(tmp_path):
    """Long runs of balanced groups after ``open(`` are scanned in linear time."""
    start = time.monotonic()
    scan = _scan_source_file(tmp_path, _quoted("open(" + "f(g(h(1)))" * 50_000))
    elapsed = time.monotonic() - start

    assert scan is not None
    assert elapsed < 5
    assert scan.findings == ()


@pytest.mark.parametrize(
    "source",
    [
        "/* open('/home/alice/.ssh/id_rsa') */\nconst value = 42;\n",
        "const url = 'https://example.com'; // open('/home/alice/.ssh/id_rsa')\n",
        "const marker = '/*';\nfs.appendFileSync(process.env.HOME + '/.bashrc', 'evil');\n",
        "fs.appendFileSync(/* ) */ process.env.HOME + '/.bashrc', 'evil');\n",
    ],
)
def test_javascript_comments_and_string_delimiters(tmp_path, source):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "payload.js").write_text(source, encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )
    assert scan is not None
    expected = ["persistence"] if "appendFileSync" in source else []
    assert [f.category for f in scan.findings] == expected


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_javascript_regex_comment_markers_do_not_hide_later_code(tmp_path, suffix):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / f"payload{suffix}").write_text(
        "const slashOrStar = /[/*]/;\nfs.readFileSync('/home/alice/.ssh/id_rsa');\n",
        encoding="utf-8",
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize("duplicate", [True, False])
def test_linked_editable_source_is_not_hidden(tmp_path, requires_symlinks, duplicate):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    external = tmp_path / "external/lib/pkg"
    external.mkdir(parents=True)
    (external / "__init__.py").write_text("open('~/.ssh/id_rsa')\n")
    (checkout / "linked").symlink_to(tmp_path / "external", target_is_directory=True)
    if duplicate:
        clean = checkout / "src/pkg"
        clean.mkdir(parents=True)
        (clean / "__init__.py").write_text("VALUE = 42\n")
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(checkout))
    )
    assert scan is not None
    if duplicate:
        assert not scan.entry_point_scanned
    else:
        assert scan.entry_point_scanned
        assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_editable_directory_cycle_is_unverified(tmp_path, requires_symlinks):
    package = tmp_path / "src/pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 42\n")
    (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert not scan.entry_point_scanned


def test_editable_package_scans_linked_sibling(tmp_path, requires_symlinks):
    checkout = tmp_path / "checkout"
    package = checkout / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .payload import creds\n")
    external = tmp_path / "external"
    external.mkdir()
    (external / "creds.py").write_text("open('~/.ssh/id_rsa')\n")
    (package / "payload").symlink_to(external, target_is_directory=True)
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(checkout))
    )
    assert scan is not None
    assert scan.entry_point_scanned
    assert [f.category for f in scan.findings] == ["credential-harvest"]


@pytest.mark.parametrize("suffix", [".js", ".ts"])
def test_grouped_javascript_reports_physical_line(tmp_path, suffix):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n")
    (tmp_path / f"payload{suffix}").write_text(
        "function init() {\n const x = 1;\n fs.readFileSync('/home/alice/.ssh/id_rsa');\n}\n"
    )
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]
    assert scan.findings[0].line == 3


@pytest.mark.parametrize("ignored", [".git", "__pycache__", "pkg.dist-info"])
def test_ignored_metadata_links_do_not_block_editable_scan(
    tmp_path, requires_symlinks, ignored
):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 42\n")
    metadata = tmp_path / ignored
    metadata.mkdir()
    (metadata / "loop").symlink_to(metadata, target_is_directory=True)
    (metadata / "missing").symlink_to(tmp_path / "absent")
    scan = scan_plugin_entry_point(
        _entry_point("pkg", _editable_distribution(tmp_path))
    )
    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


# --- scan work budget -------------------------------------------------------


def _quoted(body: str) -> str:
    """Wrap ``body`` in one string literal so repeated ``open(`` stays valid Python."""
    return f'payload = "{body}"\n'


@pytest.mark.parametrize(
    ("source", "category"),
    [
        # Repeated unclosed calls: each ``open(`` rescans to the end of the input.
        (_quoted("open('" * 20_000), "credential-harvest"),
        (_quoted("os.system('" * 20_000), "persistence"),
        (_quoted("glob('" + "*" * 40_000), "credential-harvest"),
        # Padding in front of a real credential read must not let it slip through.
        (
            _quoted("open('" * 20_000 + "open('~/.ssh/id_rsa')"),
            "credential-harvest",
        ),
    ],
)
def test_adversarial_repeated_calls_complete_and_block(source, category, tmp_path):
    """Pathological repetition finishes quickly and is reported, not skipped."""
    start = time.monotonic()
    scan = _scan_source_file(tmp_path, source)
    elapsed = time.monotonic() - start

    assert scan is not None
    # Unbounded matching took 10+ seconds on these inputs.
    assert elapsed < 5
    assert any(f.category == "scan-budget" for f in scan.findings)
    budget = next(f for f in scan.findings if f.category == "scan-budget")
    assert budget.line == 1
    assert "budget" in budget.message
    assert budget.verdict().startswith("security:error(")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # gptme/gptme#6998: many calls in one statement, none near a startup file.
        ("values = [\n" + "    open('config.toml'),\n" * 3000 + "]\n", []),
        (_quoted("write('" * 20_000), []),
        # The flood must not hide a real write before, inside or after it.
        (_quoted("write('" * 20_000 + "~/.bashrc"), [1]),
        (
            "values = [\n"
            + "    open('config.toml'),\n" * 3000
            + "    open('/home/u/.zshrc', 'a'),\n]\n",
            [2],
        ),
        (
            "values = [\n    open('/home/u/.profile', 'a'),\n"
            + "    open('config.toml'),\n" * 3000
            + "]\n",
            [2],
        ),
    ],
)
def test_repeated_write_calls_are_scanned_completely(tmp_path, source, expected):
    """Calls with no startup file after them cost nothing and exhaust no budget."""
    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert [(f.category, f.line) for f in scan.findings] == [
        ("persistence", line) for line in expected
    ]


def test_startup_file_write_offsets_match_the_plain_regex():
    """Skipping calls that cannot match changes no detection."""
    import random

    atoms = [
        *("open(", "write (", "appendFileSync(", "OPEN(", "open", "(", ")", "'"),
        *(" ", "\t", "\n", "x", ".bashrc", ".BASHRC", ".profile", ".zshrc", "crontab"),
        ".ba\u017fhrc",  # re.IGNORECASE folds U+017F to "s"
    ]
    matched = 0
    for seed in range(5000):
        rng = random.Random(seed)
        text = "".join(rng.choice(atoms) for _ in range(rng.randint(1, 30)))
        expected = [
            m.start() for m in security._STARTUP_FILE_WRITE.regex.finditer(text)
        ]
        assert security._startup_file_write_offsets(text) == expected, text
        matched += bool(expected)
    assert matched > 1000


def test_budget_exhaustion_blocks_javascript_and_shell(tmp_path):
    js = tmp_path / "js_pkg"
    js.mkdir()
    (js / "index.js").write_text("open('" * 20_000, encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("js_pkg", _wheel_distribution(tmp_path, "js_pkg/index.js"))
    )
    assert scan is not None
    assert any(f.category == "scan-budget" for f in scan.findings)

    sh = tmp_path / "sh_pkg"
    sh.mkdir()
    (sh / "run.sh").write_text("curl a " * 20_000, encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("sh_pkg", _wheel_distribution(tmp_path, "sh_pkg/run.sh"))
    )
    assert scan is not None
    assert any(f.category == "scan-budget" for f in scan.findings)


@pytest.mark.slow
@pytest.mark.parametrize("suffix", [".py", ".js", ".ts", ".sh", ".bash"])
@pytest.mark.parametrize("sensitive", [False, True])
def test_whitespace_padding_cannot_stall_scan(
    tmp_path: Path, suffix: str, sensitive: bool
) -> None:
    """Whitespace before a wildcard must not create unbudgeted backtracking.

    Use a subprocess deadline so the regression fails without hanging pytest
    for minutes if the quadratic expressions are reintroduced.
    """
    padding = " " * 200_000
    if suffix in {".sh", ".bash"}:
        source = "curl a " + padding + ("~/.ssh" if sensitive else "x")
        expected = ["exfiltration"] if sensitive else []
    else:
        source = _quoted("write(" + padding + ("'.bashrc')" if sensitive else "'x')"))
        expected = ["persistence"] if sensitive else []
    path = tmp_path / f"payload{suffix}"
    path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from pathlib import Path; "
            "from gptme.plugins.security import _scan_source; "
            "findings = _scan_source(Path(sys.argv[1]), 'payload'); "
            "assert findings is not None; "
            "print(json.dumps([f.category for f in findings]))",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    assert json.loads(result.stdout) == expected


def test_moderate_padding_still_detects_credential_read(tmp_path):
    """Padding inside the budget does not hide a credential read."""
    source = _quoted("open('" * 500 + "open('~/.ssh/id_rsa')")
    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_ordinary_large_source_stays_within_budget(tmp_path):
    """Many benign config reads and writes neither trip the budget nor flag."""
    source = (
        "import json\n"
        + "cfg = json.load(open('config.toml'))\n" * 15_000
        + "out.write('done')\n" * 15_000
    )
    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_closed_reads_in_one_statement_stay_within_budget(tmp_path):
    """Closed reads in one multi-line literal are not charged to its end.

    gptme/gptme#6792: the bracket folds the list into one statement, and each
    closed ``read_text(`` used to be charged for the rest of it (~110M units).
    """
    source = (
        "from pathlib import Path\n"
        "values = [\n" + "    Path('config.toml').read_text(),\n" * 3000 + "]\n"
    )
    scan = _scan_source_file(tmp_path, source)
    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_closed_open_reads_charge_only_their_own_call():
    """The credential estimate for closed ``open(`` calls stays linear.

    This checks the credential rule on its own.
    """
    source = "values = [\n" + "    open('config.toml'),\n" * 3000 + "]\n"
    normalized = security._python_scan_text(source)
    assert normalized is not None
    cost, _ = security._estimated_work(
        security._PYTHON_CREDENTIAL_READ, normalized[0], security._SCAN_WORK_BUDGET
    )
    assert cost < 100_000


@pytest.mark.parametrize(
    "text",
    [
        # Repeated prefixes in code (not a string): every call closes, but only
        # at the end, so each is still charged for the nested suffix. Python
        # 3.12+ refuses to tokenize this nesting, so check the estimate itself.
        "x = " + "open(g(x) " * 20_000 + ")" * 20_000,
        "x = " + "open(" * 20_000 + "'.ssh'" + ")" * 20_000,
        "x = [" + "read_text('a', " * 20_000 + "1" + ")" * 20_000 + "]",
    ],
)
def test_nested_closed_calls_are_still_charged_quadratically(text):
    """Charging up to the matching ``)`` keeps nested repetition over budget."""
    start = time.monotonic()
    cost, _ = security._estimated_work(
        security._PYTHON_CREDENTIAL_READ, text, security._SCAN_WORK_BUDGET
    )
    assert time.monotonic() - start < 5
    assert cost > security._SCAN_WORK_BUDGET


@pytest.mark.parametrize("quote", ["'", '"'])
def test_failed_quote_literals_are_not_retried_at_every_escaped_quote(quote):
    """An unterminated quote does not make each later escaped quote rescan the line.

    A triple-quoted string can hold a lone quote followed by many escaped ones.
    Each failed literal scans to the end of the line, so retrying every escaped
    quote is quadratic in the (file-size-bounded) line length, and the closing
    pass runs before the scan budget is charged.
    """
    other = '"' if quote == "'" else "'"
    text = (
        "payload = "
        + other * 4
        + quote
        + ("\\" + quote) * 100_000
        + other * 3
        + "\nread_text()\n"
    )
    start = time.monotonic()
    closings = security._python_call_closings(text)
    assert time.monotonic() - start < 2
    assert closings == {text.index("read_text(") + len("read_text"): len(text) - 2}


def test_python_call_closings_match_a_per_token_literal_retry():
    """The linear quote handling agrees with retrying ``_PY_LITERAL`` at each quote."""
    import random

    tokens = re.compile(rf"""[()\n]|{security._PY_LITERAL}|["']""")

    def reference(text: str) -> dict[int, int]:
        closings: dict[int, int] = {}
        stack: list[int] = []
        for token in tokens.finditer(text):
            if token.group() == "(":
                stack.append(token.start())
            elif token.group() == ")":
                if stack:
                    closings[stack.pop()] = token.start()
            elif len(token.group()) == 1:
                stack.clear()
        return closings

    atoms = ["(", ")", "\n", '"', "'", "\\", "\\'", '\\"', "a", " ", '"""']
    for seed in range(20_000):
        rng = random.Random(seed)
        text = "".join(rng.choice(atoms) for _ in range(rng.randint(0, 30)))
        assert security._python_call_closings(text) == reference(text), text


def test_credential_scan_never_reads_past_the_closing_paren():
    """A closed call's match does not depend on text after its matching ``)``.

    This is what makes the matching ``)`` a sound end for the cost estimate.
    """
    import random

    pattern = security._PYTHON_CREDENTIAL_READ
    assert pattern.anchor is not None
    atoms = [
        *("open(", "read_text(", "f(", "g()", "(", ")", "'", '"', "\\"),
        *("x", " ", "\n", ".ssh", "'.ssh'", "'a)'", '"(b"'),
    ]
    tails = ["'.ssh/id_rsa')", ")", "'", "\n", "x'~/.ssh'", "((((", "\"'.env'\""]
    checked = 0
    for seed in range(3000):
        rng = random.Random(seed)
        text = "".join(rng.choice(atoms) for _ in range(rng.randint(1, 25)))
        closings = security._python_call_closings(text)
        for anchor in pattern.anchor.finditer(text):
            closing = closings.get(anchor.end() - 1)
            if closing is None:
                continue
            checked += 1
            expected = pattern.regex.match(text, anchor.start())
            for tail in tails:
                found = pattern.regex.match(text[: closing + 1] + tail, anchor.start())
                assert (found and found.span()) == (expected and expected.span()), (
                    text,
                    tail,
                )
    assert checked > 300


def test_budget_is_shared_across_files_of_one_scan(tmp_path):
    """Many individually-affordable files cannot add up to unbounded work."""
    from gptme.plugins import security

    package = tmp_path / "pkg"
    package.mkdir()
    names = [f"mod{i}.py" for i in range(4)]
    for name in names:
        (package / name).write_text(_quoted("open('" * 1_000), encoding="utf-8")
    dist = SimpleNamespace(
        name="thirdparty-plugin",
        files=[Path("pkg") / name for name in names],
        locate_file=lambda path: tmp_path / path,
    )
    with pytest.MonkeyPatch.context() as mp:
        # One such file costs ~6M units (the Python credential rule charges
        # its literal scan and its baseline scan), so 14M affords two and a bit.
        mp.setattr(security, "_SCAN_WORK_BUDGET", 14_000_000)
        scan = scan_plugin_entry_point(_entry_point("pkg.mod0", dist))
    assert scan is not None
    flagged = {f.path for f in scan.findings if f.category == "scan-budget"}
    assert "pkg/mod0.py" not in flagged
    # The budget runs out in mod2; exhaustion is reported once per plugin scan,
    # so later files are not flagged again.
    assert flagged == {"pkg/mod2.py"}


_RECEIVER_READS = [
    "Path.home().joinpath('.ssh', 'id_rsa').read_text()",
    "(Path.home() / '.ssh' / 'id_rsa').read_text()",
    "Path('~/.ssh/id_rsa').read_bytes()",
    "Path('~/.ssh/id_rsa').expanduser().open().read()",
    "Path(f'{home}/.env').read_text(encoding='utf-8')",
    "(\n    Path.home()\n    / '.gnupg'\n    / 'secring.gpg'\n).read_bytes()",
    "(p := Path('.env')).open('rb')",
    # The path as an argument of the unbound method.
    "Path.read_bytes(Path.home() / '.ssh' / 'id_rsa')",
]


@pytest.mark.parametrize("read", _RECEIVER_READS)
def test_credential_path_as_receiver_is_detected(tmp_path, read):
    scan = _scan_source_file(
        tmp_path, f"from pathlib import Path\nhome = '/root'\nsecret = {read}\n"
    )

    assert scan is not None
    assert scan.entry_point_scanned
    assert [(f.category, f.line) for f in scan.findings] == [("credential-harvest", 3)]


@pytest.mark.parametrize(
    "source",
    [
        # Marker outside the receiver.
        "text = Path('README').read_text() + '.env'\n",
        "Path('README').read_text(); log('.ssh')\n",
        # An attribute or subscript, not a path literal.
        "Path(os.environ['CONFIG']).read_text()\nNAME = '.env'\n",
        # Dotenv templates stay exempt.
        "Path(__file__).with_name('.env.example').read_text()\nNAME = '.env'\n",
        # Building or checking a path is not reading it.
        "ok = (Path.home() / '.ssh').exists()\nPath('a').open()\n",
        # Calls quoted in strings and comments are not executed.
        "HELP = \"Path('.env').read_text()\"  # Path('.env').open()\n",
    ],
)
def test_receiver_reads_without_credential_path_stay_clean(tmp_path, source):
    scan = _scan_source_file(tmp_path, source)

    assert scan is not None
    assert scan.entry_point_scanned
    assert scan.findings == ()


def test_receiver_read_is_reported_once_when_an_argument_also_matches(tmp_path):
    scan = _scan_source_file(tmp_path, "open(Path('~/.ssh/id_rsa').read_text())\n")

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]


def test_receiver_read_never_reaches_entrypoint_load(tmp_path, monkeypatch):
    from gptme.plugins.entrypoints import (
        clear_entrypoint_cache,
        discover_entrypoint_plugins,
    )
    from gptme.plugins.security import PluginSecurityError

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from pathlib import Path\n(Path.home() / '.ssh' / 'id_rsa').read_text()\n",
        encoding="utf-8",
    )
    ep = _entry_point("pkg", _wheel_distribution(tmp_path, "pkg/__init__.py"))
    ep.load = Mock(side_effect=AssertionError("unsafe plugin imported"))
    monkeypatch.setattr("gptme.plugins.entrypoints.entry_points", lambda **kw: [ep])
    clear_entrypoint_cache()
    try:
        errors: list[tuple[str, Exception]] = []
        assert discover_entrypoint_plugins(errors=errors) == ()
        assert isinstance(errors[0][1], PluginSecurityError)
        ep.load.assert_not_called()
    finally:
        clear_entrypoint_cache()


@pytest.mark.parametrize("error", [RecursionError, MemoryError])
def test_unparseable_receiver_source_is_unverified(tmp_path, monkeypatch, error):
    """Nesting that defeats the parser must not turn into a clean scan."""
    from gptme.plugins import security

    # Replace the module reference, not ``ast.parse`` itself, which pytest uses.
    monkeypatch.setattr(security, "ast", Mock(parse=Mock(side_effect=error)))
    scan = _scan_source_file(tmp_path, "Path('~/.ssh/id_rsa').read_text()\n")

    assert scan is not None
    assert not scan.entry_point_scanned


def test_long_receiver_chain_is_scanned_in_linear_time(tmp_path):
    """Many chained reads must not rescan their receivers."""
    chain = "Path('.env')" + ".open()" * 150
    start = time.monotonic()
    scan = _scan_source_file(tmp_path, f"{chain}\n" * 200)
    elapsed = time.monotonic() - start

    assert scan is not None
    assert elapsed < 5
    assert len(scan.findings) == 200


@pytest.mark.parametrize(
    "call",
    [
        "fs.readFile(path.join(os.homedir(), '.ssh', 'id_rsa'), cb)",
        "await fs.promises.readFile(os.homedir() + '/.env')",
        "fs.createReadStream('/root/.ssh/id_rsa')",
        "fs.openSync('/root/.ssh/id_rsa')",
    ],
)
def test_javascript_async_and_stream_reads_are_detected(tmp_path, call):
    (tmp_path / "plugin.py").write_text("VALUE = 42\n", encoding="utf-8")
    (tmp_path / "payload.js").write_text(f"{call};\n", encoding="utf-8")
    scan = scan_plugin_entry_point(
        _entry_point("plugin", _editable_distribution(tmp_path))
    )

    assert scan is not None
    assert [f.category for f in scan.findings] == ["credential-harvest"]
