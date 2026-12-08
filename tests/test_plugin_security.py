"""Unit tests for the pre-import plugin security scanner.

These cover the scanner's own boundaries: what counts as one statement, and how
far an editable install's importable source reaches. Discovery-level behaviour
(does ``ep.load()`` run?) is covered in ``test_unified_plugins.py``.
"""

from __future__ import annotations

import json
import re
import sys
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
    ("suffix", "prefix", "ambiguous"),
    [
        (".py", "'label' + item.", False),
        (".py", r"'quoted \' label' + item.", False),
        (".py", '\'label with triple """ quotes\' + item.', False),
        (".py", "'label' + buffer.", False),
        (".py", "r'label' + item.", False),
        (".py", "'''plain text''' + item.", True),
        (".py", '"""plain text""" + item.', True),
        (".py", "Fr'{item}' + ", True),
        (".js", "`literal text` + item.", False),
        (".js", r"`literal \${text}` + item.", False),
        (".ts", "`template ${item}` + ", True),
    ],
)
def test_read_literal_boundary_confidence(
    suffix: str, prefix: str, ambiguous: bool
) -> None:
    assert security._has_ambiguous_read_literal(prefix, suffix) is ambiguous


@pytest.mark.parametrize(
    ("suffix", "args", "expected"),
    [
        (".py", "item.fixture_token", []),
        (".py", "'report' + item.fixture_token", []),
        (".py", "'report/fixture_token'", [8]),
        (".py", "'''report''' + item.fixture_token", [8]),
        (".py", "F'{item}' + item.fixture_token", [8]),
        (".js", "'report' + item.fixture_token", []),
        (".js", "`report` + item.fixture_token", []),
        (".ts", "`report ${item}` + item.fixture_token", [8]),
        (".ts", "`report ${item}/fixture_token`", [8]),
    ],
)
def test_read_match_preserves_baseline_only_when_uncertain(
    monkeypatch: pytest.MonkeyPatch, suffix: str, args: str, expected: list[int]
) -> None:
    # Exercise the matcher's control flow with an inert label rather than a
    # production filename pattern. The scanner never evaluates the input.
    def with_test_label(pattern: re.Pattern[str]) -> re.Pattern[str]:
        return re.compile(
            pattern.pattern.replace(security._CREDENTIAL_NAME, "fixture_token"),
            pattern.flags,
        )

    monkeypatch.setattr(
        security,
        "_CREDENTIAL_READ",
        replace(
            security._CREDENTIAL_READ,
            regex=with_test_label(security._CREDENTIAL_READ.regex),
        ),
    )
    monkeypatch.setattr(
        security,
        "_BASELINE_CREDENTIAL_READ",
        with_test_label(security._BASELINE_CREDENTIAL_READ),
    )
    assert (
        security._credential_read_offsets(f"value = read_text({args})", suffix)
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
        ("open('config/credentials.yaml')", True),
        ("read_text('config/credentials.ini')", True),
        ("open('/home/' + user + '/.ssh/id_rsa')", True),
        ("open(f'.env.{stage}')", True),
        ("open(f'config/.env.prod-{region}')", True),
        ("open(f'.env{suffix}')", True),
        ("open('config/.env.' + stage)", True),
        ("open(`.env.${stage}`)", True),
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
def test_javascript_credential_pattern_requires_literal_path(
    tmp_path: Path, suffix: str
) -> None:
    relative = f"config{suffix}"
    (tmp_path / relative).write_text(
        "fs.readFileSync(process.env.PLUGIN_CONFIG);\n"
        "fs.readFileSync(`${process.env.HOME}/.ssh/id_rsa`);\n"
        "fs.readFileSync(`${root}.ssh${suffix}`);\n"
        "fs.readFileSync(`${root}.gnupg${suffix}`);\n"
        "fs.readFileSync(`${root}credentials.json${suffix}`);\n"
        "fs.readFileSync(`${root}.ssh_config${suffix}`);\n"
        "fs.readFileSync('fixtures/appCredentials.csv');\n"
        "fs.readFileSync('fixtures/app.prod.env.local');\n"
        "fs.readFileSync('fixtures/app.prod.env.example');\n",
        encoding="utf-8",
    )

    scan = scan_plugin_entry_point(
        _entry_point("plugin", _wheel_distribution(tmp_path, relative))
    )

    assert scan is not None
    assert [(finding.category, finding.line) for finding in scan.findings] == [
        ("credential-harvest", 2),
        ("credential-harvest", 3),
        ("credential-harvest", 4),
        ("credential-harvest", 5),
        ("credential-harvest", 6),
        ("credential-harvest", 7),
        ("credential-harvest", 8),
    ]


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
