"""Read the available paper text and repository license."""

from __future__ import annotations

from pathlib import Path


def pdf_excerpt(path: Path) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages[:6])[:12000]
    except PdfReadError:
        return ""


def source_license(path: Path) -> str | None:
    for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
        file = path / name
        if file.is_file():
            text = file.read_text(encoding="utf-8", errors="replace")[:2500].lower()
            for phrase, identifier in (
                ("apache license", "Apache-2.0"),
                ("mit license", "MIT"),
                ("redistribution and use in source and binary forms", "BSD"),
                ("gnu general public license", "GPL"),
                ("mozilla public license", "MPL-2.0"),
            ):
                if phrase in text:
                    return identifier
    return None
