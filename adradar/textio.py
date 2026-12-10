"""Encoding-safe text I/O.

Everything AdRadar writes is UTF-8 (CSV files with a BOM, so Excel on
Windows opens them correctly). Reading accepts UTF-8 with or without BOM and
falls back to the system's legacy code page (e.g. cp1254 on Turkish Windows,
cp1252 elsewhere), which is what Excel or an older AdRadar version may have
written.
"""
from __future__ import annotations

import io
import locale
from pathlib import Path
from typing import Union

CSV_WRITE_ENCODING = "utf-8-sig"


def decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    for enc in dict.fromkeys([locale.getpreferredencoding(False), "cp1254", "cp1252"]):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def read_text(path: Union[str, Path]) -> str:
    return decode_bytes(Path(path).read_bytes())


def text_buffer(path_or_buffer) -> io.StringIO:
    """A StringIO for pandas / csv from a path, bytes buffer or text buffer."""
    if hasattr(path_or_buffer, "read"):
        raw = path_or_buffer.read()
        return io.StringIO(decode_bytes(raw) if isinstance(raw, bytes) else raw)
    return io.StringIO(read_text(path_or_buffer))


def ensure_utf8_csv(path: Path) -> bool:
    """Rewrite a CSV as UTF-8 if it was written in a legacy code page, and drop
    an incomplete last line (from a crash mid-write). Returns True if changed."""
    raw = path.read_bytes()
    text = decode_bytes(raw)
    changed = False
    try:
        raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        changed = True
    if text and not text.endswith(("\n", "\r")):
        text = text[: max(text.rfind("\n") + 1, 0)]
        changed = True
    if changed:
        path.write_text(text, encoding=CSV_WRITE_ENCODING, newline="")
    return changed
