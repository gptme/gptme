"""Recognise private keys in PEM text, for the MCP load preview."""

from __future__ import annotations

import base64
import re

# Private keys: nothing but PEM blocks, one or more, each with the encrypted-key
# headers if it has them
_PEM_BLOCK = (
    r"-----BEGIN ([A-Z0-9 ]+)-----\r?\n"
    r"(?:Proc-Type: [0-9]+,[A-Z-]+\r?\n)?"
    r"(?:DEK-Info: [A-Za-z0-9-]+,[0-9A-Fa-f]+\r?\n)?"
    r"(?:\r?\n)?"
    r"(?:[A-Za-z0-9+/]+={0,2}\r?\n)+"
    r"-----END \1-----"
)
_PEM_BLOCKS_RE = re.compile(rf"\s*(?:{_PEM_BLOCK}\s*)+")


def is_pem_blocks(value: str) -> bool:
    """True if ``value`` is private key blocks and nothing else.

    A key in a JSON env is often one line with literal "\\n" for its newlines.
    """
    if _PEM_BLOCKS_RE.fullmatch(value):
        return True
    return "\\n" in value and bool(
        _PEM_BLOCKS_RE.fullmatch(value.replace("\\r\\n", "\n").replace("\\n", "\n"))
    )


def _is_known_curve_parameters(block: str) -> bool:
    """True if an ``EC PARAMETERS`` block is exactly one known named-curve OID.

    Parameters bodies are not secret and carry no structure we could validate
    beyond their outer tag, so a free-form body could smuggle a command line
    between the markers. A named curve is a fixed, short encoding: accept only
    that, never an arbitrary DER element.
    """
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509 import ObjectIdentifier

    try:
        der = base64.b64decode("".join(block.split("\n")[1:-1]), validate=True)
    except ValueError:
        return False
    # tag 0x06 (OID), one-byte length that covers the rest
    if len(der) < 3 or der[0] != 0x06 or der[1] >= 0x80 or len(der) != 2 + der[1]:
        return False
    arcs: list[int] = []
    value = 0
    for byte in der[2:]:
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            arcs.append(value)
            value = 0
    if value or not arcs:  # last arc unterminated
        return False
    first = min(arcs[0] // 40, 2)
    dotted = ".".join(map(str, [first, arcs[0] - 40 * first, *arcs[1:]]))
    try:
        ec.get_curve_for_oid(ObjectIdentifier(dotted))
    except (ValueError, LookupError, UnsupportedAlgorithm):
        return False
    return True


def _is_standard_wrapping(block: str) -> bool:
    """True if the body is wrapped as PEM tools write it.

    A parsed key does not prove its body holds no command: the loader accepts
    any line wrapping, and some key bytes are free (an Ed25519 key takes any 32
    bytes). Short lines can therefore carry a path of the attacker's choosing
    on a line of its own ("MC4C...IEIP", "/tmp/evil", "AAAA"). Tools wrap at 64
    (OpenSSL), 70 (ssh-keygen) or 76 characters, or not at all: every line but
    the last has the same width, at least 64, and the last is no longer.
    """
    body = [
        line
        for line in block.replace("\r", "").split("\n")[1:-1]
        if re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", line)
    ]
    if not body:
        return False
    width = len(body[0])
    return (
        width >= 64
        and all(len(line) == width for line in body[:-1])
        and len(body[-1]) <= width
    )


def is_key_material(value: str) -> bool:
    """True for parsed private keys, not just base64-looking PEM text.

    Encoded line lengths and leading slashes say nothing about the decoded
    key. Validate each whole block; any unrecognised block keeps the argument
    visible. Cryptography is already provided by MCP's pyjwt[crypto] dependency.
    """
    if not is_pem_blocks(value):
        return False
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key,
        load_ssh_private_key,
    )
    from cryptography.x509 import load_pem_x509_certificate

    normalized = value.replace("\\r\\n", "\n").replace("\\n", "\n")
    has_key = False
    for block in re.finditer(_PEM_BLOCK, normalized):
        if block[1] != "EC PARAMETERS" and not _is_standard_wrapping(block[0]):
            return False
        if block[1] == "EC PARAMETERS":
            # "openssl ecparam -genkey" writes this before the key
            if _is_known_curve_parameters(block[0].replace("\r", "")):
                continue
            return False
        try:
            if block[1] == "CERTIFICATE":
                # a key+certificate bundle: the certificate must parse too
                load_pem_x509_certificate(block[0].encode())
                continue
            # ssh-keygen's default container is not read by load_pem_private_key
            load = (
                load_ssh_private_key
                if block[1] == "OPENSSH PRIVATE KEY"
                else load_pem_private_key
            )
            load(block[0].encode(), password=None)
            has_key = True
        except (ValueError, TypeError, UnsupportedAlgorithm):
            # Includes encrypted keys we cannot validate without a password.
            # Shape alone is never permission to hide a command operand.
            return False
    return has_key
