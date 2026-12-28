"""Files that hold a login by convention ask wherever they are, not only at home.

``cat ~/.npmrc`` always asked; a project's ``.npmrc`` or a downloaded
``credentials.json`` did not. Inert commands and synthetic files only.
"""

from pathlib import Path

import pytest

from gptme.hooks.guardrails import _find_secret_path_in_cmd
from gptme.tools.shell_validation import is_allowlisted

LOGIN_FILES = [
    ".netrc",
    "_netrc",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".my.cnf",
    ".git-credentials",
    ".vault-token",
    ".credentials.json",
    "credentials.json",
    "service-account.json",
    "service_account.json",
    "service-account-key.json",
    "serviceAccountKey.json",
]
ORDINARY_FILES = [
    "tokens.py",
    "credentials.py",
    "package.json",
    "service.json",
    "service-account.md",
    "credentials.json.example",
    ".npmignore",
    ".gitignore",
    "secrets/README.md",
    # Often a template, a chart or a fixture; see ``_LOGIN_FILE_NAMES``.
    "templates/secrets.yaml",
    "token.txt",
]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    root = tmp_path / "project"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in (*LOGIN_FILES, *ORDINARY_FILES):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("login=synthetic\n")
    monkeypatch.chdir(root)
    return root


@pytest.mark.parametrize("name", LOGIN_FILES)
@pytest.mark.parametrize(
    "command",
    ["cat {}", "head -n 5 {}", "tail {}", "grep login {}", "cat ./{}", "cat < {}"],
)
def test_reading_a_login_file_asks(project: Path, command: str, name: str) -> None:
    cmd = command.format(name)
    assert not is_allowlisted(cmd, project)
    assert _find_secret_path_in_cmd(cmd, project) is not None


@pytest.mark.parametrize(
    "command", ["less {}", "cp {} /tmp/x", "source {}", ". {}", "base64 {}"]
)
@pytest.mark.parametrize("name", [".npmrc", ".netrc", "credentials.json"])
def test_other_readers_ask(project: Path, command: str, name: str) -> None:
    assert not is_allowlisted(command.format(name), project)


@pytest.mark.parametrize("command", ["less {}", "cp {} /tmp/x", "source {}", ". {}"])
def test_guardrail_reports_other_readers(project: Path, command: str) -> None:
    for name in (".npmrc", ".netrc", ".pgpass", ".git-credentials"):
        assert _find_secret_path_in_cmd(command.format(name), project) is not None


@pytest.mark.parametrize("name", ORDINARY_FILES)
def test_reading_an_ordinary_file_does_not_ask(project: Path, name: str) -> None:
    assert is_allowlisted(f"cat {name}", project)
    assert _find_secret_path_in_cmd(f"cat {name}", project) is None


@pytest.mark.parametrize(
    "command",
    [
        "ls .npmrc credentials.json",  # reports names, prints no contents
        "grep credentials.json package.json",  # the pattern, not a file
        "grep -rn nothing-matches .",
    ],
)
def test_naming_a_login_file_without_reading_it_does_not_ask(
    project: Path, command: str
) -> None:
    assert is_allowlisted(command, project)


GLOBS = [".npm*", ".git*", ".n*", "cred*.json", "*.json", "service*", "[c]red*.json"]


@pytest.mark.parametrize("glob", GLOBS)
@pytest.mark.parametrize("command", ["cat {}", "cd sub && cat {}", "cat sub/{}"])
def test_a_glob_asks_if_it_matches_a_login_file(
    project: Path, command: str, glob: str
) -> None:
    (project / "sub").mkdir()
    for name in LOGIN_FILES:
        (project / "sub" / name).write_text("login=synthetic\n")
    assert not is_allowlisted(command.format(glob), project)


@pytest.mark.parametrize("glob", GLOBS)
def test_a_glob_without_a_login_file_does_not_ask(project: Path, glob: str) -> None:
    for name in LOGIN_FILES:
        (project / name).unlink()
    assert is_allowlisted(f"cat {glob}", project)


@pytest.mark.parametrize(
    ("line", "asks"),
    [
        ("engine-strict=true", False),
        ("registry=https://registry.example/", False),
        ("always-auth=true", False),
        ("always-auth", False),
        ("auth-type=web", False),
        ("registry=https://registry.example/api/npm/npm-virtual/", False),
        ("//registry.example/api/npm/npm-virtual/:_authToken=${NPM_TOKEN}", False),
        ("//registry.example/:_authToken=", False),
        ("//my-domain-111122223333.d.example/:_authToken=${NPM_TOKEN}", False),
        ("//registry.example/:_authToken=${NPM_TOKEN}", False),
        ('//registry.example/:_authToken = "${NPM_TOKEN}"', False),
        ("registry=https://${NAME}:${PASS}@registry.example/", False),
        ("fetch-retries=5", False),
        ("save-prefix='~'", False),
        ("@scope:registry=https://registry.example:8080/", False),
        # Not a known setting, so a search too complex to evaluate asks.
        ("init-author-name=Somebody", True),
        ("# ask for a token before you publish", True),
        ("# token: ${NPM_TOKEN}", True),
        ("; see https://docs.example/about-authentication#tokens", True),
        # A value alone, or under a name that doesn't say "login".
        ("npm_synthetic", True),
        ("00000000-0000-0000-0000-000000000000", True),
        ("API=synthetic", True),
        ("save-exact=synthetic", True),
        ("//registry.example/:_authToken=synthetic", True),
        ('"//registry.example/:_authToken"=synthetic', True),
        ("# //registry.example/:_authToken=synthetic", True),
        ("//registry.example/:_authToken=${A}synthetic", True),
        ("//registry.example/:_authToken=${A:-synthetic}", True),
        ("_auth = synthetic", True),
        ("NPM_TOKEN=synthetic", True),
        ("//registry.example/:_password=synthetic", True),
        ("registry=https://user:synthetic@registry.example/", True),
        ("registry=https://synthetic@registry.example/", True),
        ("https-proxy=http://me@corp.example:synthetic@proxy.example:80/", True),
        # Without "=", or in the query of an address.
        ("# token: synthetic", True),
        ("; token: c3ludGhldGlj=", True),
        ("# password synthetic1", True),
        ("# npm_synthetic", True),
        ("# 00000000-0000-0000-0000-000000000000", True),
        ("//registry.example/:_authToken synthetic", True),
        ("registry=https://registry.example/?token=synthetic", True),
        ("# https://registry.example/?token=synthetic", True),
        ("https://user:synthetic@registry.example/", True),
        # As a folder of the address.
        ("registry=https://npm.example/s1ynthet2icto3ken/account/", True),
        ("registry=https://npm.example/account/s1ynthet2icto3ken", True),
        ("registry=https://npm.example/synthetictokenwithoutdigits/", True),
        ("//npm.example/s1ynthet2icto3ken/:always-auth=true", True),
        ("# " + "a" * 1000, True),
        # Not a line end for grep, which prints all of it.
        ("save=true\f//registry.example/:_authToken=synthetic", True),
        ("_authToken\u2028=synthetic", True),
        ('key="-----BEGIN PRIVATE KEY-----"', True),
    ],
)
@pytest.mark.parametrize("search", ["grep -rn 'a.*b' .", "grep -rnv '^#' ."])
def test_searching_a_project_asks_only_if_its_npmrc_holds_a_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search: str, line: str, asks: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".npmrc").write_text(f"save-exact=true\r\n{line}\r\n", newline="")
    assert is_allowlisted(search, tmp_path) is not asks


def test_bare_token_line_in_the_npmrc_at_home_asks(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npmrc = Path.home() / ".npmrc"
    npmrc.write_text("save-exact=true\nnpm_synthetic\n")
    assert not is_allowlisted("grep -rn npm_ ~", project)
    assert _find_secret_path_in_cmd("grep -rn npm_ ~", project) is not None


@pytest.mark.parametrize(
    ("search", "asks"),
    [
        ("grep -rn TODO .", False),
        ("grep -rn save-exact .", False),
        ("grep -rn publish .", True),
        # The harmless line brings its neighbour along.
        ("grep -rn -C1 save-exact .", True),
        ("grep -rn -A1 save-exact .", True),
        ("grep -rzn save-exact .", True),
    ],
)
def test_other_npmrc_lines_ask_only_if_the_search_prints_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search: str, asks: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".npmrc").write_text("save-exact=true\n# before you publish\n")
    assert is_allowlisted(search, tmp_path) is not asks


def test_npmrc_that_links_to_another_secret_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("API=synthetic\n")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / ".npmrc").symlink_to("../.env")
    assert not is_allowlisted("grep -Rn 'API.*=' app", tmp_path)
