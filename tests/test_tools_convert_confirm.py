"""convert writes only to the destination that was shown at the prompt."""

from unittest.mock import patch

from gptme.hooks import ConfirmAction
from gptme.hooks.confirm import ConfirmationResult
from gptme.tools import convert
from gptme.tools.convert import ConversionResult


def _png(tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    return src


class _EchoConverter(convert.Converter):
    """Write the source bytes to the staged output; no external tool needed."""

    name = "echo"
    supported = [("text/plain", "txt")]

    def is_available(self, avail):
        return True

    def _convert(self, src, dest, quality="medium", **kwargs):
        dest.write_text(src.read_text())
        return ConversionResult(True, dest, self.name)


def _use_echo_converter(monkeypatch):
    monkeypatch.setattr(convert, "_CONVERTERS", [_EchoConverter()])
    monkeypatch.setattr(convert, "_detect_mime", lambda path: "text/plain")


def _answer(action: ConfirmAction):
    return patch(
        "gptme.hooks.get_confirmation",
        return_value=ConfirmationResult(action=action),
    )


def test_declined_confirmation_keeps_the_existing_file(tmp_path):
    """A declined confirmation must stop the conversion before any write."""
    src = _png(tmp_path)
    dest = tmp_path / "out.jpg"
    dest.write_text("keep")

    with (
        _answer(ConfirmAction.SKIP) as mock_confirm,
        patch("gptme.tools.convert.convert_file") as mock_convert,
    ):
        convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    mock_convert.assert_not_called()
    assert dest.read_text() == "keep"
    assert "Overwrite" in mock_confirm.call_args.kwargs["preview"]


def test_symlinked_parent_directory_names_its_target(tmp_path):
    """A symlinked parent dir is shown too, not only a symlinked file."""
    src = _png(tmp_path)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    dest = link_dir / "out.jpg"

    with (
        _answer(ConfirmAction.SKIP) as mock_confirm,
        patch("gptme.tools.convert.convert_file") as mock_convert,
    ):
        convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    mock_convert.assert_not_called()
    assert str(real_dir / "out.jpg") in mock_confirm.call_args.kwargs["preview"]


def test_approved_write_lands(tmp_path, monkeypatch):
    """An approved conversion writes the output at the shown destination."""
    _use_echo_converter(monkeypatch)
    src = tmp_path / "in.txt"
    src.write_text("converted")
    dest = tmp_path / "out.txt"

    with _answer(ConfirmAction.CONFIRM):
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    assert "Converted" in result.content
    assert dest.read_text() == "converted"


def test_destination_swapped_after_confirmation_aborts(tmp_path, monkeypatch):
    """A destination replaced by a symlink while the prompt is open is not followed."""
    _use_echo_converter(monkeypatch)
    src = tmp_path / "in.txt"
    src.write_text("converted")
    dest = tmp_path / "out.txt"
    dest.write_text("original")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")

    def swap_then_approve(**_kwargs):
        dest.unlink()
        dest.symlink_to(secret)
        return ConfirmationResult(action=ConfirmAction.CONFIRM)

    with patch("gptme.hooks.get_confirmation", side_effect=swap_then_approve):
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    assert "changed since confirmation" in result.content
    assert secret.read_text() == "secret"
    assert dest.is_symlink()


def test_symlink_planted_at_a_new_destination_aborts(tmp_path, monkeypatch):
    """The same holds when the destination did not exist at the prompt."""
    _use_echo_converter(monkeypatch)
    src = tmp_path / "in.txt"
    src.write_text("converted")
    dest = tmp_path / "out.txt"
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")

    def plant_then_approve(**_kwargs):
        dest.symlink_to(secret)
        return ConfirmationResult(action=ConfirmAction.CONFIRM)

    with patch("gptme.hooks.get_confirmation", side_effect=plant_then_approve):
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    assert "changed since confirmation" in result.content
    assert secret.read_text() == "secret"


def test_relative_output_escaping_workspace_is_rejected(tmp_path, monkeypatch):
    """A relative output may not traverse out of the workspace."""
    src = _png(tmp_path)
    _use_echo_converter(monkeypatch)
    monkeypatch.setattr(convert, "current_workspace", lambda: tmp_path)

    with (
        patch("gptme.hooks.get_confirmation") as mock_confirm,
        patch("gptme.tools.convert.convert_file") as mock_convert,
    ):
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": "../escape.txt"}
        )

    assert "escapes the workspace" in result.content
    mock_confirm.assert_not_called()
    mock_convert.assert_not_called()
    assert not (tmp_path.parent / "escape.txt").exists()
