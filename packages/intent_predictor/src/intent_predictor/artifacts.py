"""Portable hashes for text artifacts checked out on different operating systems."""

import hashlib

TEXT_HASH_VERSION = "sha256-lf-normalized-text-v1"


def text_sha256(raw):
    """Ignore Git CRLF conversion while retaining all other content changes."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
