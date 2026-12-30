"""HEIC, the format an iPhone saves its photos in."""

# The major brands of HEVC-coded HEIF files; ``mif1`` is the generic one.
_HEIF_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"}


def is_heif(data: bytes) -> bool:
    """Whether the bytes are a HEIC/HEIF picture, whatever its name says."""
    return data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS


def register_heif() -> bool:
    """Let Pillow open HEIC pictures. False where pi-heif has no wheel."""
    try:
        from pi_heif import register_heif_opener  # deferred: loads libheif
    except ImportError:
        return False
    register_heif_opener()
    return True
