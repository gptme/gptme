"""A command that drops pictures or charts from an Excel file says so."""

import os
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path

import pytest

from gptme.tools.shell import execute_shell_impl
from gptme.util import workbook_parts
from gptme.util.workbook_parts import Unchecked, lost_parts_note, workbooks_in

PICTURE = "<xdr:pic><xdr:blipFill/></xdr:pic>"
TEXT_BOX = "<xdr:sp macro=''><xdr:spPr/></xdr:sp>"
NEW_CHART = (
    f"<mc:AlternateContent><mc:Fallback>{TEXT_BOX}</mc:Fallback></mc:AlternateContent>"
)


@pytest.fixture(autouse=True)
def state(tmp_path_factory, monkeypatch) -> Path:
    folder = tmp_path_factory.mktemp("state")
    monkeypatch.setenv("XDG_STATE_HOME", str(folder))
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    return folder


@pytest.fixture
def opened(monkeypatch) -> list:
    """What ZipFile was asked to open: that alone lists every member."""
    calls = []
    real = zipfile.ZipFile

    def spy(file, *args, **kwargs):
        calls.append(file)
        return real(file, *args, **kwargs)

    monkeypatch.setattr(workbook_parts.zipfile, "ZipFile", spy)
    return calls


def write(path: Path, drawing=PICTURE + TEXT_BOX, charts=1, media=1) -> Path:
    def add(name: str, content: str) -> None:
        # A fixed date: the same arguments make the same bytes.
        zf.writestr(zipfile.ZipInfo(name), content)

    with zipfile.ZipFile(path, "w") as zf:
        add("xl/workbook.xml", "<workbook/>")
        add("xl/drawings/drawing1.xml", f"<xdr:wsDr>{drawing}</xdr:wsDr>")
        for n in range(charts):
            add(f"xl/charts/chart{n}.xml", "<c:chartSpace/>")
            add(f"xl/charts/style{n}.xml", "<cs:chartStyle/>")
        for n in range(media):
            add(f"xl/media/image{n}.png", "logo")
    return path


@pytest.mark.parametrize(
    ("after", "said"),
    [
        ({"drawing": TEXT_BOX}, "lost 1 of 1 picture."),
        ({"drawing": PICTURE}, "lost 1 of 1 shape or text box."),
        ({"charts": 0}, "lost 1 of 1 chart."),
        ({"drawing": "", "charts": 0}, "picture, 1 of 1 chart, 1 of 1 shape or"),
    ],
)
def test_names_what_is_gone_and_keeps_the_earlier_file(tmp_path, after, said):
    book = write(tmp_path / "budget.xlsx")
    original = book.read_bytes()
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, **after)

    note = lost_parts_note(before)

    assert f"`{book}` lost 1 of 1 " in note
    assert said in note
    copy = Path(note.split("as it was before: `")[1].split("`")[0])
    assert copy.name == "budget.xlsx"
    assert copy.read_bytes() == original


def test_says_nothing_when_nothing_is_lost(tmp_path):
    # The same logo twice: some programs store it twice, others once.
    book = write(tmp_path / "budget.xlsx", drawing=PICTURE * 2, media=2)
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    assert before
    write(book, drawing=PICTURE * 2, media=1)
    assert lost_parts_note(before) == ""
    book.unlink()
    assert lost_parts_note(before) == ""


@pytest.mark.parametrize("damage", [lambda data: b"", lambda data: data[:-50]])
def test_says_when_a_file_is_damaged(tmp_path, damage):
    book = write(tmp_path / "budget.xlsx")
    original = book.read_bytes()
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    book.write_bytes(damage(original))

    note = lost_parts_note(before)

    assert f"`{book}` is damaged" in note
    assert "content is missing" not in note
    assert Path(note.split("as it was before: `")[1][:-2]).read_bytes() == original


def test_a_password_is_no_damage(tmp_path):
    book = write(tmp_path / "budget.xlsx")
    before = workbooks_in("python lock.py budget.xlsx", tmp_path)
    book.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(1000))
    note = lost_parts_note(before)
    assert "damaged" not in note
    assert "it has a password" in note


def test_warns_without_a_place_for_the_earlier_file(tmp_path, monkeypatch):
    def no_home():
        raise RuntimeError("Could not determine home directory.")

    book = write(tmp_path / "budget.xlsx")
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, charts=0)
    monkeypatch.setattr(workbook_parts, "get_state_dir", no_home)
    note = lost_parts_note(before)
    assert "lost 1 of 1 chart." in note
    assert "as it was before" not in note


def test_what_old_programs_show_instead_of_a_chart_is_no_shape(tmp_path):
    book = write(tmp_path / "budget.xlsx", drawing=NEW_CHART)
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, drawing="", charts=0)
    assert "lost 1 of 1 chart. " in lost_parts_note(before)


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"load_workbook('my budget.xlsx')\"",
        'python edit.py "my budget.xlsx"',
        "python edit.py my\\ budget.xlsx",
        "python - <<'PY'\np='{dir}/my budget.xlsx'\nw=load_workbook(p)\nPY",
        "cd / && cd {dir} && python edit.py 'my budget.xlsx'",
        'cd {parent} && cd {name} && python edit.py "$PWD/my budget.xlsx"',
        "python a.py 'my budget.xlsx'; python b.py '../{name}/my budget.xlsx'",
    ],
)
def test_finds_the_file_in_a_command(tmp_path, command):
    book = write(tmp_path / "my budget.xlsx")
    command = (
        command.replace("{dir}", str(tmp_path))
        .replace("{parent}", str(tmp_path.parent))
        .replace("{name}", tmp_path.name)
    )
    assert list(workbooks_in(command, tmp_path)) == [book.resolve()]


@pytest.mark.parametrize(
    "command",
    [
        "cp plain.xlsx budget.xlsx",
        "cp office/plain.xlsx budget.xlsx",
        "python edit.py budget.xlsx.bak broken.xlsx folder.xlsx missing.xlsx",
    ],
)
def test_leaves_other_commands_alone(tmp_path, command):
    write(tmp_path / "budget.xlsx")
    write(tmp_path / "budget.xlsx.bak")
    (tmp_path / "broken.xlsx").write_bytes(b"not a zip")
    (tmp_path / "folder.xlsx").mkdir()
    assert workbooks_in(command, tmp_path) == {}


@pytest.mark.parametrize("text", ["A", "a.b/", ".xlsx_", ".xlsx ", "'.xlsx", "cd x;"])
def test_a_long_command_costs_next_to_nothing(tmp_path, text):
    command = "python x.py budget.xlsx " + text * (1_000_000 // len(text))
    start = time.perf_counter()
    workbooks_in(command, tmp_path)
    assert time.perf_counter() - start < 2


def test_shell_tool_tells_the_model_and_the_user(tmp_path):
    book = write(tmp_path / "budget.xlsx")
    script = tmp_path / "edit.py"
    script.write_text(
        "import sys, zipfile\n"
        "with zipfile.ZipFile(sys.argv[1], 'w') as z: z.writestr('xl/workbook.xml', '')\n"
    )
    command = f"'{sys.executable}' '{script}' '{book}'"

    [first] = execute_shell_impl(command, logdir=None)
    assert "lost 1 of 1 picture, 1 of 1 chart" in first.content
    assert first.terminal_display_content is not None
    assert "lost 1 of 1 picture" in first.terminal_display_content

    [second] = execute_shell_impl(command, logdir=None)
    assert "lost" not in second.content


@pytest.mark.parametrize(
    "command",
    [
        "sh -c 'python edit.py budget.xlsx'",
        "cd ../my\\ files && python ../edit.py budget.xlsx",
        "cd ~ && python edit.py 'my files/budget.xlsx'",
        "python edit.py ~/my\\ files/budget.xlsx",
    ],
)
def test_finds_the_file_from_other_folders(tmp_path, monkeypatch, command):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    folder = tmp_path / "my files"
    folder.mkdir()
    book = write(folder / "budget.xlsx")
    assert list(workbooks_in(command, folder)) == [book.resolve()]


def test_counts_a_logo_in_the_page_header(tmp_path):
    book = write(tmp_path / "budget.xlsx", drawing="")
    with zipfile.ZipFile(book, "a") as zf:
        zf.writestr("xl/drawings/vmlDrawing1.vml", "<v:imagedata o:relid='rId1'/>")
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, drawing="")
    assert "lost 1 of 1 picture." in lost_parts_note(before)


def many_members(path: Path) -> Path:
    """A valid workbook with a picture and more members than anybody needs."""
    write(path)
    with zipfile.ZipFile(path, "a") as zf:
        for n in range(workbook_parts._MAX_MEMBERS):
            zf.writestr(f"x{n}", "")
    # The end record says that there is one member. ZipFile lists all anyway.
    data = bytearray(path.read_bytes())
    end = data.rindex(b"PK\x05\x06")
    data[end + 8 : end + 12] = b"\x01\x00\x01\x00"
    path.write_bytes(data)
    with zipfile.ZipFile(path) as zf:
        assert len(zf.namelist()) > workbook_parts._MAX_MEMBERS
    return path


def too_large(path: Path) -> Path:
    write(path)
    with path.open("ab") as file:
        file.truncate(workbook_parts._MAX_TOTAL_BYTES + 1)
    return path


@pytest.mark.parametrize("make", [many_members, too_large])
def test_never_opens_a_huge_file(tmp_path, opened, make):
    book = make(tmp_path / "budget.xlsx")
    opened.clear()
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    assert opened == []

    # Only a command that wrote to the file has to be told.
    assert lost_parts_note(before) == ""
    with book.open("ab") as file:
        file.write(b"more")
    opened.clear()
    note = lost_parts_note(before)
    assert f"may have removed pictures or charts from `{book}`" in note
    assert f"and has {book.stat().st_size:,} now." in note
    assert opened == []
    book.unlink()
    assert lost_parts_note(before) == ""

    # The same when it is the command that makes it huge.
    write(book)
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    assert before
    make(book)
    opened.clear()
    note = lost_parts_note(before)
    assert f"may have removed pictures or charts from `{book}`" in note
    assert "The file as it was before: `" in note
    assert opened == []


@pytest.mark.parametrize(
    ("parts", "told"),
    [
        ({"drawing": "", "charts": 0, "media": 0}, False),
        ({"drawing": "", "charts": 1, "media": 0}, True),
    ],
)
def test_says_nothing_about_a_huge_file_of_plain_data(
    tmp_path, monkeypatch, parts, told
):
    book = write(tmp_path / "export.xlsx", **parts)
    data = book.read_bytes().replace(b"xl/drawings/drawing1", b"xl/worksheets/sheet1")
    book.write_bytes(data)
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", len(data) - 1)
    before = workbooks_in("python edit.py export.xlsx", tmp_path)
    book.write_bytes(data + b"more")
    assert ("may have removed" in lost_parts_note(before)) is told


def test_tells_when_the_list_of_members_is_too_long_to_look_at(tmp_path, monkeypatch):
    write(tmp_path / "export.xlsx", drawing="", charts=0)
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 10)
    monkeypatch.setattr(workbook_parts, "_TAIL_BYTES", 100)
    assert workbooks_in("python edit.py export.xlsx", tmp_path) != {}


def test_a_huge_file_does_not_hide_a_small_one(tmp_path):
    too_large(tmp_path / "huge.xlsx")
    book = write(tmp_path / "budget.xlsx")
    before = workbooks_in("python edit.py huge.xlsx budget.xlsx", tmp_path)
    write(book, charts=0)
    note = lost_parts_note(before)
    assert "lost 1 of 1 chart." in note
    assert "huge.xlsx" not in note


def test_all_files_together_have_a_limit(tmp_path, monkeypatch):
    first = write(tmp_path / "a.xlsx")
    write(tmp_path / "b.xlsx")
    size = first.stat().st_size
    command = "python edit.py a.xlsx b.xlsx"

    def unchecked() -> list[str]:
        found = workbooks_in(command, tmp_path)
        assert len(found) == 2
        return [p.name for p, book in found.items() if isinstance(book, Unchecked)]

    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 2 * size)
    assert unchecked() == []
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 2 * size - 1)
    assert unchecked() == ["b.xlsx"]


def test_a_file_counts_once_however_many_folders_lead_to_it(tmp_path, monkeypatch):
    # Nothing to lose in it, so it is not among the results.
    data_only = write(tmp_path / "data.xlsx", drawing="", charts=0)
    book = write(tmp_path / "report.xlsx")
    size = data_only.stat().st_size + book.stat().st_size
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", size)
    command = f"cd {tmp_path} && python edit.py {data_only} report.xlsx"
    assert list(workbooks_in(command, tmp_path)) == [book.resolve()]


def test_all_files_together_have_a_limit_after_the_command_too(tmp_path, monkeypatch):
    books = [write(tmp_path / name) for name in ("a.xlsx", "b.xlsx")]
    before = workbooks_in("python edit.py a.xlsx b.xlsx", tmp_path)
    for book in books:
        write(book, drawing="")
    size = books[0].stat().st_size
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 2 * size)
    assert lost_parts_note(before).count("` lost ") == 2
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 2 * size - 1)
    note = lost_parts_note(before)
    assert note.count("` lost 1 of 1") == 1
    assert "gptme couldn't check it" in note


@pytest.mark.parametrize("grown", ["a.xlsx", "b.xlsx"])
def test_a_file_left_alone_needs_no_check(tmp_path, monkeypatch, grown):
    books = [write(tmp_path / name) for name in ("a.xlsx", "b.xlsx")]
    monkeypatch.setattr(workbook_parts, "_MAX_TOTAL_BYTES", 2 * books[0].stat().st_size)
    before = workbooks_in("python edit.py a.xlsx b.xlsx", tmp_path)
    write(tmp_path / grown, media=4)
    assert lost_parts_note(before) == ""


def test_does_not_unpack_huge_drawings(tmp_path):
    book = tmp_path / "budget.xlsx"
    blanks = " " * workbook_parts._MAX_DRAWING_BYTES
    with zipfile.ZipFile(book, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/drawings/drawing1.xml", PICTURE + blanks)
    assert book.stat().st_size < 100_000
    (found,) = workbooks_in("python edit.py budget.xlsx", tmp_path).values()
    assert isinstance(found, Unchecked)


@pytest.mark.parametrize(
    "compression", [zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA]
)
def test_does_not_unpack_a_drawing_that_understates_its_size(tmp_path, compression):
    book = tmp_path / "budget.xlsx"
    size = 5 * workbook_parts._MAX_DRAWING_BYTES
    with zipfile.ZipFile(book, "w", compression) as zf:
        zf.writestr("xl/drawings/drawing1.xml", PICTURE + " " * size)
    data = bytearray(book.read_bytes())
    at = data.rindex(b"PK\x01\x02") + 24
    data[at : at + 4] = (10).to_bytes(4, "little")

    tracemalloc.start()
    try:
        assert workbook_parts._count_parts(bytes(data)) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < workbook_parts._MAX_DRAWING_BYTES


def test_leaves_an_encrypted_file_alone(tmp_path):
    book = write(tmp_path / "budget.xlsx")
    data = bytearray(book.read_bytes())
    for signature, flags in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        at = data.find(signature)
        while at >= 0:
            data[at + flags] |= 1
            at = data.find(signature, at + 1)
    book.write_bytes(data)
    with zipfile.ZipFile(book) as zf, pytest.raises(RuntimeError, match="encrypted"):
        zf.read("xl/drawings/drawing1.xml")
    assert workbooks_in("python edit.py budget.xlsx", tmp_path) == {}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.timeout(20)
def test_does_not_wait_for_a_named_pipe(tmp_path):
    book = tmp_path / "budget.xlsx"
    os.mkfifo(book)
    assert workbooks_in("python edit.py budget.xlsx", tmp_path) == {}
    book.unlink()

    write(book)
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    book.unlink()
    os.mkfifo(book)
    assert lost_parts_note(before) == ""


linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs bwrap's /proc")


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.setattr(workbook_parts, "get_sandbox_root", folder.resolve)
    return folder


@pytest.mark.parametrize(
    ("sandbox", "outside"), [("none", True), ("docker", True), ("bwrap", False)]
)
def test_reads_what_the_command_can_reach(
    tmp_path, workspace, monkeypatch, sandbox, outside
):
    monkeypatch.setenv("GPTME_SANDBOX", sandbox)
    book = write(tmp_path / "budget.xlsx")
    try:
        (workspace / "link.xlsx").symlink_to(book)
    except OSError:
        pytest.skip("needs symlinks")
    for name in ("link.xlsx", "../budget.xlsx", str(book)):
        found = workbooks_in(f"python edit.py '{name}'", workspace)
        assert list(found) == ([book.resolve()] if outside else []), name
    # Nor is anything said about a large file out there.
    too_large(book)
    assert bool(workbooks_in(f"python edit.py '{book}'", workspace)) == outside


@linux_only
def test_in_a_sandbox_the_command_cannot_point_elsewhere(
    tmp_path, workspace, monkeypatch
):
    monkeypatch.setenv("GPTME_SANDBOX", "bwrap")
    book = write(workspace / "budget.xlsx")
    before = workbooks_in("python edit.py budget.xlsx", workspace)
    write(book, charts=0)
    note = lost_parts_note(before)
    assert "lost 1 of 1 chart." in note
    assert "Commands in the sandbox can't open it, the user can." in note

    book.unlink()
    try:
        book.symlink_to(write(tmp_path / "other.xlsx", charts=0))
    except OSError:
        pytest.skip("needs symlinks")
    assert lost_parts_note(before) == ""


def test_says_where_the_copy_is_when_the_current_folder_is_gone(monkeypatch):
    def gone():
        raise FileNotFoundError

    monkeypatch.setattr(workbook_parts, "_sandbox", gone)
    note = workbook_parts._earlier_file("budget.xlsx", b"data", ())
    assert "The file as it was before: `" in note
    assert "sandbox" not in note


@linux_only
def test_in_a_sandbox_the_size_of_a_file_outside_is_not_said(
    tmp_path, workspace, monkeypatch
):
    monkeypatch.setenv("GPTME_SANDBOX", "bwrap")
    book = too_large(workspace / "budget.xlsx")
    before = workbooks_in("python edit.py budget.xlsx", workspace)
    assert isinstance(before[book.resolve()], Unchecked)
    book.unlink()
    book.symlink_to(too_large(tmp_path / "other.xlsx"))
    assert lost_parts_note(before) == ""


@linux_only
@pytest.mark.parametrize("swapped", ["file", "folder"])
def test_in_a_sandbox_a_late_swap_gains_nothing(
    tmp_path, workspace, monkeypatch, swapped
):
    """A process left behind points the path outside just before it is opened."""
    monkeypatch.setenv("GPTME_SANDBOX", "bwrap")
    secret = tmp_path / "secret"
    secret.mkdir()
    write(secret / "budget.xlsx")
    folder = workspace / "reports"
    folder.mkdir()
    book = write(folder / "budget.xlsx")
    assert workbook_parts._read(book, 10_000)
    real = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if Path(path) == book and not book.resolve().is_relative_to(secret):
            if swapped == "file":
                book.unlink()
                book.symlink_to(secret / "budget.xlsx")
            else:
                folder.rename(workspace / "moved")
                folder.symlink_to(secret)
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    assert workbook_parts._read(book, 10_000) is None
    assert book.resolve() == secret / "budget.xlsx"


def test_keeps_each_earlier_file_once_and_for_a_week(tmp_path, state):
    book = tmp_path / "budget.xlsx"

    def lose(**earlier) -> Path:
        write(book, **earlier)
        before = workbooks_in("python edit.py budget.xlsx", tmp_path)
        write(book, drawing="", charts=0)
        note = lost_parts_note(before)
        return Path(note.split("as it was before: `")[1].split("`")[0])

    first = lose()
    assert state in first.parents
    assert lose() == first
    assert zipfile.is_zipfile(first)

    # What the next command finds may be damaged already: keep both.
    second = lose(drawing=TEXT_BOX)
    assert second != first
    assert first.exists()

    old = time.time() - workbook_parts._KEEP_COPIES_SECONDS - 60
    os.utime(first, (old, old))
    os.utime(first.parent, (old, old))
    assert lose(drawing=TEXT_BOX) == second
    assert not first.parent.exists()
    assert second.exists()


def test_keeps_what_a_command_made_of_an_earlier_copy(tmp_path):
    def kept(note: str) -> Path:
        return Path(note.split("as it was before: `")[1].split("`")[0])

    book = write(tmp_path / "budget.xlsx")
    original = book.read_bytes()
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, drawing=TEXT_BOX)
    copy = kept(lost_parts_note(before))

    # The model starts again from the copy, more than a week later, and the
    # command works on both files.
    old = time.time() - workbook_parts._KEEP_COPIES_SECONDS - 60
    os.utime(copy.parent, (old, old))
    write(book)
    before = workbooks_in(f"python edit.py budget.xlsx {copy}", tmp_path)
    assert len(before) == 2
    edited = write(copy, drawing=PICTURE).read_bytes()
    write(book, drawing=TEXT_BOX)
    notes = lost_parts_note(before).splitlines()[1:3]

    assert copy.read_bytes() == edited
    for note in notes:
        assert kept(note) != copy
        assert kept(note).name == "budget.xlsx"
        assert kept(note).read_bytes() == original


@pytest.mark.parametrize("sandbox", ["none", "bwrap"])
def test_keeps_what_an_earlier_command_made_of_a_copy(tmp_path, monkeypatch, sandbox):
    monkeypatch.setenv("GPTME_SANDBOX", sandbox)
    copy = workbook_parts._keep("budget.xlsx", b"earlier", [])
    assert workbook_parts._keep("budget.xlsx", b"earlier", []) == copy
    copy.write_bytes(b"repaired by the model")  # larger than before

    second = workbook_parts._keep("budget.xlsx", b"earlier", [])
    assert second != copy
    assert second.read_bytes() == b"earlier"
    assert copy.read_bytes() == b"repaired by the model"
    assert workbook_parts._keep("budget.xlsx", b"earlier", []) == second


@pytest.mark.parametrize("name", ["budget.xlsx", "out/budget.xlsx"])
def test_keeps_an_old_copy_that_a_command_only_reads(tmp_path, name):
    copy = workbook_parts._keep("budget.xlsx", b"earlier", [])
    read = copy.parent / name
    read.parent.mkdir(exist_ok=True)
    read.write_bytes(b"rebuilt")
    old = time.time() - workbook_parts._KEEP_COPIES_SECONDS - 60
    for path in (*copy.parent.rglob("*"), copy.parent):
        os.utime(path, (old, old))

    workbook_parts._keep("other.xlsx", b"something else", [read])
    assert read.read_bytes() == b"rebuilt"


@pytest.mark.parametrize("name", ["budget.xlsx", "unzipped/xl/workbook.xml"])
def test_keeps_an_old_copy_that_somebody_works_on(tmp_path, name):
    copy = workbook_parts._keep("budget.xlsx", b"earlier", [])
    work = copy.parent / name
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_bytes(b"before")
    old = time.time() - workbook_parts._KEEP_COPIES_SECONDS - 60
    for path in (*copy.parent.rglob("*"), copy.parent):
        os.utime(path, (old, old))
    work.write_bytes(b"repaired")

    workbook_parts._keep("other.xlsx", b"something else", [])
    assert work.read_bytes() == b"repaired"

    os.utime(work, (old, old))
    workbook_parts._keep("other.xlsx", b"something else", [])
    assert not copy.parent.exists()


def test_an_old_copy_taken_into_use_during_the_cleanup_stays(tmp_path, monkeypatch):
    copy = workbook_parts._keep("budget.xlsx", b"earlier", [])
    old = time.time() - workbook_parts._KEEP_COPIES_SECONDS - 60
    for path in (copy, copy.parent):
        os.utime(path, (old, old))
    is_old = workbook_parts._is_old
    used: list[Path] = []

    def use_after_the_first_look(place: Path) -> bool:
        answer = is_old(place)
        if not used:
            used.append(place)
            assert workbook_parts._keep("budget.xlsx", b"earlier", []) == copy
        return answer

    monkeypatch.setattr(workbook_parts, "_is_old", use_after_the_first_look)
    workbook_parts._remove_old_copies(copy.parent.parent, [])
    assert used == [copy.parent]
    assert copy.read_bytes() == b"earlier"


@pytest.mark.parametrize("exists", [True, False])
def test_never_writes_over_a_copy_changed_at_that_moment(tmp_path, monkeypatch, exists):
    """Another gptme saves its work between the look at the copy and the writing."""
    copy = workbook_parts._keep("budget.xlsx", b"earlier", [])
    if not exists:
        copy.unlink()
    read = workbook_parts._read

    def read_then_change(path: Path, *args, **kwargs):
        data = read(path, *args, **kwargs)
        if path == copy:
            copy.write_bytes(b"work")
        return data

    monkeypatch.setattr(workbook_parts, "_read", read_then_change)
    workbook_parts._keep("budget.xlsx", b"earlier", [])
    assert copy.read_bytes() == b"work"


def test_names_the_copy_when_the_cleanup_fails(tmp_path, monkeypatch):
    book = write(tmp_path / "budget.xlsx")
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, drawing="", charts=0)

    def fail(path: Path):
        raise PermissionError(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "iterdir", fail)
        note = lost_parts_note(before)
    assert "as it was before: `" in note


def test_says_it_in_the_plural(tmp_path):
    book = write(tmp_path / "budget.xlsx", drawing=TEXT_BOX * 2)
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, drawing="")
    assert "lost 2 of 2 shapes or text boxes." in lost_parts_note(before)
