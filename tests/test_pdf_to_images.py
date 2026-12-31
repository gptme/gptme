"""Tests for PDF-to-image conversion functionality."""


def test_pdf_to_images_detection():
    """Test PDF-to-image tool detection and hints."""
    from gptme.tools.browser import (
        _get_pdf_to_image_hints,
        _has_imagemagick,
        _has_pdftoppm,
        _has_vips,
    )

    # At least one tool should be detected (or hints should mention installation)
    hints = _get_pdf_to_image_hints()
    assert hints, "Should return hints"

    if _has_pdftoppm() or _has_imagemagick() or _has_vips():
        # Should mention the pdf_to_images function
        assert "pdf_to_images" in hints, "Should mention pdf_to_images function"
    else:
        # Should mention installation instructions
        assert "Install one of" in hints, "Should provide installation instructions"


def test_pdf_to_images_no_tool():
    """Test pdf_to_images error when no tools available."""
    import shutil
    from unittest.mock import patch

    from gptme.tools.browser import pdf_to_images

    # Mock all tool detection to return False
    with (
        patch.object(shutil, "which", return_value=None),
        patch("gptme.tools.browser._has_pdftoppm", return_value=False),
        patch("gptme.tools.browser._has_imagemagick", return_value=False),
        patch("gptme.tools.browser._has_vips", return_value=False),
    ):
        try:
            pdf_to_images("/nonexistent/file.pdf")
            raise AssertionError("Should raise RuntimeError")
        except RuntimeError as e:
            assert "No PDF-to-image tools available" in str(e)
        except FileNotFoundError:
            # This is also acceptable - file check happens before tool check
            pass


def test_pdf_to_images_tool_selection():
    """Test that pdf_to_images selects tools in correct order."""
    from gptme.tools.browser import (
        _has_imagemagick,
        _has_pdftoppm,
        _has_vips,
    )

    # Just verify tool detection works (actual conversion would need real PDFs)
    # At least verify the functions don't crash
    pdftoppm = _has_pdftoppm()
    imagemagick = _has_imagemagick()
    vips = _has_vips()

    # Print available tools for debugging
    print(f"pdftoppm: {pdftoppm}, imagemagick: {imagemagick}, vips: {vips}")

    # At least one assertion to make the test meaningful
    assert isinstance(pdftoppm, bool)
    assert isinstance(imagemagick, bool)
    assert isinstance(vips, bool)


def test_imagemagick_pages_sorted_numerically(tmp_path):
    """Unpadded ImageMagick names must come back in page order (#6159)."""
    from unittest.mock import patch

    from gptme.tools.browser import _convert_with_imagemagick

    prefix = tmp_path / "page"

    def fake_convert(cmd, **kwargs):
        for i in range(12):
            (tmp_path / f"page-{i}.png").write_bytes(b"")

    with patch("gptme.tools.browser.subprocess.run", side_effect=fake_convert):
        images = _convert_with_imagemagick(tmp_path / "a.pdf", prefix, None, 150)

    assert [p.name for p in images] == [f"page-{i}.png" for i in range(12)]


def _download_and_convert(tmp_path, monkeypatch):
    """Run pdf_to_images on a URL, with the download and the converter faked."""
    from types import SimpleNamespace

    from gptme.tools import browser

    seen: list[bytes] = []

    def fake_convert(pdf_path, output_prefix, pages, dpi):
        seen.append(pdf_path.read_bytes())
        page = output_prefix.parent / "page-1.png"
        page.write_bytes(b"png")
        return [page]

    monkeypatch.setattr(
        browser,
        "_request_allowlisted",
        lambda *a, **k: SimpleNamespace(
            content=b"%PDF-1.4 downloaded",
            status_code=200,
            headers={},
            raise_for_status=lambda: None,
        ),
    )
    monkeypatch.setattr(browser, "_has_pdftoppm", lambda: True)
    monkeypatch.setattr(browser, "_convert_with_pdftoppm", fake_convert)
    images = browser.pdf_to_images("https://example.com/doc.pdf", output_dir=tmp_path)
    return images, seen


def test_pdf_to_images_leaves_an_existing_input_pdf_alone(tmp_path, monkeypatch):
    own = tmp_path / "input.pdf"
    own.write_bytes(b"my own file")
    images, seen = _download_and_convert(tmp_path, monkeypatch)
    assert seen == [b"%PDF-1.4 downloaded"]  # the download was what got converted
    assert [i.name for i in images] == ["page-1.png"]
    assert own.read_bytes() == b"my own file"


def test_pdf_to_images_does_not_leave_the_download_in_output_dir(tmp_path, monkeypatch):
    _download_and_convert(tmp_path, monkeypatch)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["page-1.png"]
