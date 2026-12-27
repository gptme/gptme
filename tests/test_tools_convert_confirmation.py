"""convert asks before it writes its output file (gptme/gptme#6739)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from gptme.hooks import ConfirmAction
from gptme.hooks.confirm import ConfirmationResult
from gptme.tools import convert
from gptme.tools.convert import ConversionResult


def _png(tmp_path):
    src = tmp_path / "in.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n")
    return src


def test_declined_does_not_write(tmp_path):
    """A declined confirmation stops convert before it writes."""
    src = _png(tmp_path)
    dest = tmp_path / "out.jpg"

    with (
        patch(
            "gptme.hooks.get_confirmation",
            return_value=ConfirmationResult(action=ConfirmAction.SKIP),
        ) as mock_confirm,
        patch("gptme.tools.convert.convert_file") as mock_convert,
    ):
        result = convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    mock_confirm.assert_called_once()
    assert str(dest) in mock_confirm.call_args.kwargs["preview"]
    mock_convert.assert_not_called()
    assert result.metadata == {"tool_status": "denied"}
    assert not dest.exists()


def test_confirmed_converts(tmp_path):
    """A confirmed call runs the conversion."""
    src = _png(tmp_path)
    dest = tmp_path / "out.jpg"
    dest.write_bytes(b"old")

    with (
        patch(
            "gptme.hooks.get_confirmation",
            return_value=ConfirmationResult(action=ConfirmAction.CONFIRM),
        ) as mock_confirm,
        patch(
            "gptme.tools.convert.convert_file",
            return_value=ConversionResult(
                success=True, output_path=dest, converter_used="image"
            ),
        ) as mock_convert,
    ):
        convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )

    assert "Overwrite" in mock_confirm.call_args.kwargs["preview"]
    mock_convert.assert_called_once()


def test_dry_run_skips_confirmation(tmp_path):
    """A dry run writes nothing, so it does not ask."""
    src = _png(tmp_path)
    dest = tmp_path / "out.jpg"

    with (
        patch("gptme.hooks.get_confirmation") as mock_confirm,
        patch(
            "gptme.tools.convert.convert_file",
            return_value=ConversionResult(
                success=True,
                output_path=dest,
                converter_used="image",
                metadata={"dry_run": True},
            ),
        ) as mock_convert,
    ):
        convert._execute_convert(
            None,
            None,
            {"input_path": str(src), "output_path": str(dest), "dry_run": "true"},
        )

    mock_confirm.assert_not_called()
    assert mock_convert.call_args.kwargs.get("dry_run") is True


def _confirm_preview(src, dest) -> str:
    with (
        patch(
            "gptme.hooks.get_confirmation",
            return_value=ConfirmationResult(action=ConfirmAction.SKIP),
        ) as mock_confirm,
        patch("gptme.tools.convert.convert_file"),
    ):
        convert._execute_convert(
            None, None, {"input_path": str(src), "output_path": str(dest)}
        )
    return mock_confirm.call_args.kwargs["preview"]


def test_preview_names_symlink_target(tmp_path):
    """The write lands on the symlink's target, so the preview must name it."""
    src = _png(tmp_path)
    real = tmp_path / "elsewhere" / "important.jpg"
    real.parent.mkdir()
    real.write_bytes(b"old")
    link = tmp_path / "out.jpg"
    link.symlink_to(real)

    preview = _confirm_preview(src, link)

    assert "Overwrite" in preview
    assert str(real.resolve()) in preview


def test_preview_names_dangling_symlink_target(tmp_path):
    """A dangling link is a new file at its target, not at the link's name."""
    src = _png(tmp_path)
    real = tmp_path / "elsewhere" / "new.jpg"
    real.parent.mkdir()
    link = tmp_path / "out.jpg"
    link.symlink_to(real)

    preview = _confirm_preview(src, link)

    assert "Write" in preview
    assert "Overwrite" not in preview
    assert str(real.resolve()) in preview


def test_unstatable_destination_does_not_crash(tmp_path):
    """exists() raising (e.g. EACCES) must not escape the tool."""
    src = _png(tmp_path)
    dest = tmp_path / "out.jpg"

    real_exists = Path.exists

    def exists(self, *args, **kwargs):
        if self.name == dest.name:
            raise PermissionError("denied")
        return real_exists(self, *args, **kwargs)

    with patch.object(Path, "exists", exists):
        preview = _confirm_preview(src, dest)

    assert "Write" in preview
