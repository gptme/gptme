"""A command that drops pictures or charts from an Excel file says so."""

import sys
import tempfile
import time
import zipfile
from pathlib import Path

import pytest

from gptme.tools.shell import execute_shell_impl
from gptme.util.workbook_parts import lost_parts_note, workbooks_in

PICTURE = "<xdr:pic><xdr:blipFill/></xdr:pic>"
TEXT_BOX = "<xdr:sp macro=''><xdr:spPr/></xdr:sp>"
NEW_CHART = (
    f"<mc:AlternateContent><mc:Fallback>{TEXT_BOX}</mc:Fallback></mc:AlternateContent>"
)


@pytest.fixture(autouse=True)
def copies_in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def write(path: Path, drawing=PICTURE + TEXT_BOX, charts=1, media=1) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")
        zf.writestr("xl/drawings/drawing1.xml", f"<xdr:wsDr>{drawing}</xdr:wsDr>")
        for n in range(charts):
            zf.writestr(f"xl/charts/chart{n}.xml", "<c:chartSpace/>")
            zf.writestr(f"xl/charts/style{n}.xml", "<cs:chartStyle/>")
        for n in range(media):
            zf.writestr(f"xl/media/image{n}.png", "logo")
    return path


@pytest.mark.parametrize(
    ("after", "said"),
    [
        ({"drawing": TEXT_BOX}, "lost 1 of 1 picture."),
        ({"drawing": PICTURE}, "lost 1 of 1 shape or text box."),
        ({"charts": 0}, "lost 1 of 1 chart."),
    ],
)
def test_names_what_is_gone_and_keeps_the_earlier_file(tmp_path, after, said):
    book = write(tmp_path / "budget.xlsx")
    original = book.read_bytes()
    before = workbooks_in("python edit.py budget.xlsx", tmp_path)
    write(book, **after)

    note = lost_parts_note(before)

    assert f"`{book}` {said}" in note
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
    book.write_bytes(b"not a zip")
    assert lost_parts_note(before) == ""
    book.unlink()
    assert lost_parts_note(before) == ""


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
