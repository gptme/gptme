"""gptme's own memory, lessons and skills are notes, not logins."""

import shutil
from pathlib import Path

import pytest

from gptme.guards import check
from gptme.guards.secret_path import (
    _command_may_leave_folder,
    _is_secret_path,
    reads_secret,
)
from gptme.hooks.guardrails import (
    _file_tool_secret_path_reason,
    _ipython_secret_path_reason,
    _rag_index_secret_path_reason,
    _read_secret_path_reason,
)
from gptme.tools.base import ToolUse

LOGINS = ("config.toml", "config.local.toml", "credentials.toml", "twitter.json")
LOGIN_DIRS = ("credentials", "auth", "oauth", "mcp-oauth")


@pytest.fixture(params=["default", "xdg", "linked"])
def config_dir(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """gptme's config directory: the usual one, a moved one, and a link to dotfiles."""
    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.chdir(work)
    config = home / ".config" / "gptme"
    if request.param == "xdg":
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
        config = home / "xdg" / "gptme"
    if request.param == "linked":
        (home / "dotfiles" / "agent").mkdir(parents=True)
        config.parent.mkdir()
        config.symlink_to(home / "dotfiles" / "agent")
    for name in ("memory", "lessons", "skills", *LOGIN_DIRS):
        (config / name).mkdir(parents=True)
        (config / name / "a.md").write_text("walnuts\n")
    for name in LOGINS:
        (config / name).write_text('key = "sk-123"\n')
    (config / "memory" / "link.md").symlink_to(config / "config.toml")
    (config / "memory" / "up").symlink_to(config)
    return config


def _denied(command: str) -> bool:
    decision = check(command, cwd=Path.cwd(), env={})
    assert decision.rule in ("", "secret-path"), decision
    return decision.action == "deny"


def _file_reasons(path: str) -> list[str | None]:
    return [
        _file_tool_secret_path_reason(ToolUse("patch", [path], "x")),
        _file_tool_secret_path_reason(ToolUse("save", [path], "x")),
        _read_secret_path_reason(ToolUse("read", [], path)),
    ]


@pytest.mark.parametrize("folder", ["memory", "lessons", "skills"])
def test_notes_are_not_secret(config_dir: Path, folder: str) -> None:
    for name in ("a.md", "new.md", "deep/er/new.md", "tea (green).md"):
        assert _file_reasons(str(config_dir / folder / name)) == [None] * 3
    (config_dir / "memory" / "link.md").unlink()
    (config_dir / "memory" / "up").unlink()
    for command in (
        f"ls {config_dir}/{folder}",
        f"ls -la {config_dir}/{folder}/",
        f"find {config_dir}/{folder} -name 'a*'",
        f"cat {config_dir}/{folder}/a.md",
        f"cat {config_dir}/{folder}/*.md",
        f"grep -rn walnuts {config_dir}/{folder}",
        f"wc -l {config_dir}/{folder}/a.md | sort",
        f"ls {config_dir}/{folder}/git",
        f"echo 'likes github' >> {config_dir}/{folder}/a.md",
        f"cat {config_dir}/{folder}/git-cd.md",
        f"sed -i /walnuts/d '{config_dir}/{folder}/a.md'",
        f"echo 'no walnuts' >> {config_dir}/{folder}/a.md",
        f"sed -i 's/walnuts/nuts/g' {config_dir}/{folder}/a.md",
        f"sed -n 1,5p {config_dir}/{folder}/a.md 2>/dev/null || true",
        f"echo 'uses git; and cd' >> {config_dir}/{folder}/a.md && echo done",
        f"mkdir -p {config_dir}/{folder}/x\ncat {config_dir}/{folder}/a.md 2>&1",
        f"cat > {config_dir}/{folder}/a.md <<'EOF'\n# Food\nit's git; no nuts\nEOF\nls",
        f"rm {config_dir}/{folder}/a.md",
    ):
        assert not _denied(command), command


def test_home_spellings(config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = "~/" + str(config_dir.relative_to(Path.home()))
    assert _file_reasons(f"{config}/memory/a.md") == [None] * 3
    for spelling in (
        config,
        config.replace("~", "$HOME"),
        config.replace("~", "${HOME}"),
    ):
        assert not _denied(f"cat {spelling}/memory/a.md")
        assert _denied(f"cat {spelling}/config.toml")


def test_the_rest_of_the_directory_stays_secret(config_dir: Path) -> None:
    for name in (
        *LOGINS,
        *(f"{d}/a.md" for d in LOGIN_DIRS),
        "memory.toml",
        "new-login",
    ):
        assert all(_file_reasons(str(config_dir / name))), name
        assert _denied(f"cat {config_dir}/{name}"), name
    for command in (
        f"ls {config_dir}",
        f"grep -r key {config_dir}",
        f"cat {config_dir}/*",
        f"cat {config_dir}/*/a.md",
        f"cat {config_dir}/m*/a.md",
        f"cat {config_dir}/{{memory/a.md,config.toml}}",
        f"cat {config_dir}/memory/a.md {config_dir}/config.toml",
    ):
        assert _denied(command), command


@pytest.mark.parametrize(
    "path",
    [
        "memory/../twitter.json",
        "memory/./../twitter.json",
        "memory/deep/../../twitter.json",
        "skills/../oauth/a.md",
        "memory/link.md",
        "memory/up/config.toml",
        "memory/up/oauth/a.md",
        "memory/up/new-login",
    ],
)
def test_no_way_out_of_a_note_folder(config_dir: Path, path: str) -> None:
    assert all(_file_reasons(f"{config_dir}/{path}"))
    assert _denied(f"cat {config_dir}/{path}")
    assert _denied(f"cp {config_dir}/{path} out.txt")


@pytest.mark.parametrize(
    "command",
    [
        # twitter.json is no name the guard knows: only the way out gives it away.
        "cat {memory}/*",
        "cat {memory}/*.md",
        "cat {memory}/.*/twitter.json",
        "cat {memory}/.?/twitter.json",
        "grep -r key {memory}/.*",
        "cat {memory}/{{.,x}}./twitter.json",
        "ls {memory}/a.md; cat ../../twitter.json",
        "ls {memory}/a.md; cat '.'./twitter.json",
        "ls {memory}/a.md; cat \\.\\./twitter.json",
        "X=.; cat {memory}/$X$X/twitter.json",
        "cat `echo {memory} | cut -c1-9`/twitter.json",
        "(cat {memory}/a.md)",
        "cat {memory}/[.]*",
        "cd {memory} && cat ../twitter.json",
        "cd {memory} && cat up/twitter.json",
        "cd {memory} && git diff",
        "pushd {memory}; cat link.md",
        "ls; cd {memory}",
        "git -C {memory} log -p",
        "git -C {memory} show HEAD:twitter.json",
        "GIT_PAGER=cat git -C {memory} show",
        "timeout 5 git -C {memory} show",
        "/usr/bin/git -C {memory} show",
        "/usr/lib/git-core/git -C {memory} show HEAD:twitter.json",
        "env -C {memory} /usr/lib/git-core/git-log -p",
        "hub -C {memory} show",
        "'git' -C {memory} show",
        "ls;>x hub -C {memory} show",
        ">cat hub -C {memory} show",
        "ls\nhub -C {memory} show",
        "ls & hub -C {memory} show",
        "X=1 hub -C {memory} show",
        "echo '<<EOF'\nhub -C {memory} show\nEOF",
        "cat <<EOF\nEOF\nhub -C {memory} show\nEOF",
        "cat <<EOF | hub -C {memory} show\nEOF",
        "echo hub -C {memory} show | sed 's/^//e'",
        "sort --compress-program=x {memory}/a.md",
        "rg --pre x key {memory}",
        "sed 1e {memory}/a.md",
        "find -files0-from {memory}/a.md",
        "echo '<<E \n'; hub -C {memory} show; echo '\nE\n'",
        "find x ';' cat -exec hub -C {memory} show ';'",
        "find x '' cat -exec hub -C {memory} show +",
        "printf -v HOME %s%s . .; cat {memory}/$HOME/twitter.json",
        "cat <<A 'x\n' ; hub -C {memory} show\nA\ny'",
        "find {memory} -exec hub show ';'",
        "if true; then cd {memory}; fi",
        "dirname {memory} | xargs -I% cat %/twitter.json",
        "echo {memory} | sed s/memory/twitter.json/ | xargs cat",
        "tar -C {memory} -cf - ../twitter.json",
    ],
)
def test_commands_that_lead_out(config_dir: Path, command: str) -> None:
    assert _denied(command.format(memory=config_dir / "memory"))


@pytest.mark.parametrize(
    "command",
    [
        "ls # '\nhub show\n# '",
        "sed '1e hub show' x",
        "sed -n -e '1e hub show' x",
        "sed -n p -e '1e hub show' x",
        "sed 's/a/b/;1e hub show' x",
        "echo 'a",
        "ls |& hub show",
        "find x '>' -exec hub show ';'",
        "ls <<E\n\tE\nls '\nE\nhub show\n'",
    ],
)
def test_a_program_hidden_in_a_plain_command(command: str) -> None:
    assert _command_may_leave_folder(command)


def test_from_inside_a_note_folder(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if config_dir.is_symlink():
        pytest.skip("the working directory has the link's target as its name")
    monkeypatch.chdir(config_dir / "memory")
    assert not _denied("cat ./a.md")
    assert _denied("cat ./link.md")
    assert _denied("cat ../twitter.json")
    assert _denied("cat .*/twitter.json")
    assert _denied("cd ..")
    assert _file_reasons("a.md") == [None] * 3
    assert all(_file_reasons("../twitter.json"))


def test_whole_folder_is_a_link(config_dir: Path) -> None:
    shutil.rmtree(config_dir / "lessons")
    (config_dir / "lessons").symlink_to(config_dir / "oauth")
    assert all(_file_reasons(f"{config_dir}/lessons/a.md"))
    assert _denied(f"cat {config_dir}/lessons/a.md")
    elsewhere = Path.home() / "notes"
    elsewhere.mkdir()
    (elsewhere / "a.md").write_text("walnuts\n")
    shutil.rmtree(config_dir / "skills")
    (config_dir / "skills").symlink_to(elsewhere)
    assert _file_reasons(f"{config_dir}/skills/a.md") == [None] * 3
    assert not _denied(f"cat {config_dir}/skills/a.md")


def test_link_to_a_login_that_is_a_link(config_dir: Path) -> None:
    target = Path.home() / "stow" / "x"
    target.parent.mkdir()
    (config_dir / "twitter.json").rename(target)
    (config_dir / "twitter.json").symlink_to(target)
    (config_dir / "memory" / "hop.md").symlink_to(config_dir / "twitter.json")
    assert all(_file_reasons(f"{config_dir}/memory/hop.md"))
    assert _denied(f"cat {config_dir}/memory/hop.md")
    assert _file_reasons(f"{config_dir}/memory/a.md") == [None] * 3


def test_link_to_another_secret(config_dir: Path) -> None:
    (config_dir / "memory" / "ssh.md").symlink_to(Path.home() / ".ssh" / "config")
    assert _is_secret_path(f"{config_dir}/memory/ssh.md")


def test_reads_secret_follows_the_same_rule(config_dir: Path) -> None:
    memory = config_dir / "memory"
    (memory / "link.md").unlink()
    (memory / "up").unlink()
    assert not reads_secret(f"cat {memory}/a.md", Path.cwd())
    assert reads_secret(f"cat {memory}/a.md; cat ../../x", Path.cwd())


def test_secret_names_in_a_note_folder(config_dir: Path) -> None:
    for name in (".env", "server.pem", "id_rsa", "config.local.toml"):
        assert all(_file_reasons(f"{config_dir}/skills/x/{name}")), name


def test_python_stays_strict(config_dir: Path) -> None:
    """``Path(...).parent`` leads out in ways the guard does not follow."""
    code = f"from pathlib import Path\nprint((Path('{config_dir}/memory').parent / 'config.toml').read_text())"
    assert _ipython_secret_path_reason(code)


def test_indexing_stays_strict(config_dir: Path) -> None:
    """The indexer reads what a link in the folder points to, here ``config.toml``."""
    code = f"rag_index('{config_dir}/memory')"
    assert _rag_index_secret_path_reason(ToolUse("rag", [], code))
    native = ToolUse("rag.rag_index", [f"{config_dir}/memory"], None)
    assert _rag_index_secret_path_reason(native)
    notes = ToolUse("rag", [], "rag_index('notes')")
    assert _rag_index_secret_path_reason(notes) is None


@pytest.mark.parametrize("link", ["..", "../config.toml", "../oauth"])
def test_no_link_is_moved_into_a_note_folder(config_dir: Path, link: str) -> None:
    memory = config_dir / "memory"
    Path("up").symlink_to(link)
    Path("-up").symlink_to(link)
    Path("-").symlink_to(link)
    Path("folder").mkdir()
    Path("folder/up").symlink_to(link)
    Path("a.md").write_text("walnuts\n", encoding="utf-8")
    for command in (
        f"mv up {memory}/",
        f"mv a.md up {memory}/",
        f"mv * {memory}/",
        f"mv -t {memory} up",
        f"cp -P up {memory}/",
        f"mv folder {memory}/",
        f"cp -r folder {memory}/",
        f"mv up x; mv x {memory}/",
        f"mv -- -up {memory}/",
        f"cp -P -- a.md -up {memory}/",
        f"mv - {memory}/new",
        f"mv -f - {memory}/new",
        f"cp -P - {memory}/new",
    ):
        assert _denied(command), command
    assert not _denied(f"mv a.md {memory}/")
    assert not _denied(f"mv -- a.md {memory}/")
    assert not _denied(f"cp ~/work/a.md {memory}/b.md")


@pytest.mark.parametrize("source", ["*", "?p", "[u]p", "a*", "~+/up", "~-/a.md"])
def test_no_source_only_the_shell_can_expand(config_dir: Path, source: str) -> None:
    """``dotglob`` or ``nocaseglob`` let a glob match more than the guard sees."""
    Path("a.md").write_text("walnuts\n", encoding="utf-8")
    Path(".up").symlink_to("..")
    for command in ("mv", "cp -P"):
        assert _denied(f"{command} {source} {config_dir}/memory/"), command


@pytest.mark.parametrize(
    "command",
    [
        "mv a.md {memory}/b.md; grep -r sk- {memory}/b.md",
        "cp a.md {memory}/b.md && cat {memory}/b.md",
        "grep -r sk- {memory}\nmv a.md {memory}/b.md",
        "cp a.md {memory}/b.md & rg sk- {memory}",
        "cp -s ~/work/a.md {memory}/b.md",
        "cp -l a.md {memory}/b.md",
        "cp --symbolic-link ~/work/a.md {memory}/b.md",
        "cp --link a.md {memory}/b.md",
    ],
)
def test_files_are_moved_in_by_a_command_of_their_own(
    config_dir: Path, command: str
) -> None:
    memory = config_dir / "memory"
    (memory / "link.md").unlink()
    (memory / "up").unlink()
    Path("a.md").write_text("walnuts\n", encoding="utf-8")
    assert _denied(command.format(memory=memory))
    assert not _denied(f"mv a.md {memory}/b.md")


def test_links_in_a_note_folder_are_not_followed(config_dir: Path) -> None:
    memory = config_dir / "memory"
    for command in (
        f"grep -R sk- {memory}",
        f"grep -inR sk- {memory}",
        f"grep --dereference-recursive sk- {memory}",
        f"rg -L sk- {memory}",
        f"rg -nL sk- {memory}",
        f"rg --follow sk- {memory}",
        f"cp -rL {memory} m",
        f"cp -r --dereference {memory} m",
        f"cp {memory}/* .",
        f"find -L {memory} -name '*.toml'",
    ):
        assert _denied(command), command
    assert not _denied(f"grep -rn walnuts {memory}")
    assert not _denied(f"cp {memory}/a.md .")


def test_followed_link_to_a_secret_folder(config_dir: Path) -> None:
    if config_dir.is_symlink():
        pytest.skip("the link's target has a name no rule knows")
    work = Path.cwd()
    (work / "a" / "b").mkdir(parents=True)
    (work / "a" / "b" / "cfg").symlink_to(config_dir)
    (work / "c").mkdir()
    (work / "c" / "cfg").symlink_to(config_dir)
    (work / "d").mkdir()
    (work / "d" / "docs").symlink_to(work)
    for command in ("grep -R sk- a", "grep -R sk- c", "rg -L sk- c", "rg -L sk-"):
        assert _denied(command), command
        assert reads_secret(command, work), command
    for command in (
        "grep -r sk- c",
        "rg sk- c",
        "grep -Rl sk- c",
        "grep -R --exclude-dir=cfg sk- c",
        "grep -R sk- d",
    ):
        assert not _denied(command), command


def test_a_removed_process_cwd_does_not_deny_every_copy(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone() -> str:
        raise FileNotFoundError("cwd removed")

    monkeypatch.setattr("os.getcwd", gone)
    for command in ("cp a b", "mv a b"):
        assert check(command, env={}).action == "allow", command
        assert not reads_secret(command), command
    copy = check(f"cp {config_dir}/memory/link.md b", env={})
    assert (copy.action, copy.rule) == ("deny", "secret-path")


def test_writes_through_a_glob_do_not_follow_a_link(config_dir: Path) -> None:
    Path("a.md").write_text("tea\n", encoding="utf-8")
    memory = config_dir / "memory"
    (memory / "u*").mkdir()  # a real name with a glob in it hides nothing
    for command in (
        f"echo x > {memory}/l*.md",
        f"tee {memory}/u*/config.toml <<< x",
        f"rm {memory}/u?/twitter.json",
        f"touch {memory}/u*/new.toml",
        f"cp a.md {memory}/l*.md",
        f"rm {memory}/**/config.toml",
        f"tr a b < {memory}/l*.md",
        f"rm {config_dir}/memory/*/up/config.toml",
    ):
        assert _denied(command), command
    (memory / "link.md").rename(memory / ".link.md")
    assert _denied(f"echo x > {memory}/*.md")  # ``shopt -s dotglob``
    (memory / ".link.md").unlink()
    (memory / "up").unlink()
    (memory / "b.md").symlink_to(memory / "a.md")
    for command in (
        f"rm {memory}/*.md",
        f"rm {config_dir}/skills/*/old.md",
        f"tr a b < {memory}/a*.md",
    ):
        assert not _denied(command), command


def test_copying_a_note_with_errors_silenced(config_dir: Path) -> None:
    Path("a.md").write_text("tea\n", encoding="utf-8")
    Path("up").symlink_to(config_dir)
    Path("a 2>&1").symlink_to(config_dir)
    memory = config_dir / "memory"
    for end in ("2>/dev/null", "2>&1", "2>/dev/null 2>&1\n"):
        assert not _denied(f"cp a.md {memory}/ {end}"), end
        assert _denied(f"cp up {memory}/ {end}"), end
    assert _denied(f"mv 'a 2>&1' {memory}/")
    assert _denied(f"mv -t {memory} 'a 2>&1'")


def test_a_dash_name_after_the_first_file_is_a_file(config_dir: Path) -> None:
    """With ``POSIXLY_CORRECT`` set, options end at the first file."""
    Path("a.md").write_text("tea\n", encoding="utf-8")
    Path("-up").symlink_to(config_dir)
    memory = config_dir / "memory"
    assert _denied(f"mv a.md -up {memory}/")
    assert _denied(f"mv -- -up {memory}/")
    assert not _denied(f"mv -f -- a.md {memory}/")
    assert not _denied(f"cp -v a.md {memory}/")
