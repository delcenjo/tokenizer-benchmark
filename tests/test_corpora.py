from __future__ import annotations

from tokbench.corpora import strip_gutenberg_boilerplate, trim_to_bytes


def test_strip_gutenberg_boilerplate_keeps_only_body():
    raw = (
        "The Project Gutenberg eBook of Some Book\n"
        "...\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK SOME BOOK ***\n"
        "Chapter 1\n"
        "It was a dark and stormy night.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK SOME BOOK ***\n"
        "some license footer text\n"
    )
    body = strip_gutenberg_boilerplate(raw, "Some Book")
    assert body == "Chapter 1\nIt was a dark and stormy night."


def test_strip_gutenberg_boilerplate_missing_markers_raises():
    import pytest

    with pytest.raises(ValueError, match="could not find Gutenberg markers"):
        strip_gutenberg_boilerplate("just some plain text, no markers here", "Mystery Book")


def test_trim_to_bytes_noop_when_under_budget():
    text = "short text"
    assert trim_to_bytes(text, 1000) == text


def test_trim_to_bytes_cuts_on_line_boundary():
    text = "line one\nline two\nline three\n"
    trimmed = trim_to_bytes(text, len("line one\nline two"))
    assert trimmed == "line one"
    assert "line three" not in trimmed


def test_trim_to_bytes_does_not_split_multibyte_utf8():
    # "ñ" is 2 bytes in utf-8; make sure trimming never yields invalid utf-8
    text = "ñ" * 50
    trimmed = trim_to_bytes(text, 51)  # odd byte budget, mid-character
    trimmed.encode("utf-8")  # must not raise
    assert len(trimmed.encode("utf-8")) <= 51
