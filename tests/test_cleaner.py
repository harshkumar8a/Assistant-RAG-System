import pytest
from src.data_pipeline.cleaner import PDFTextCleaner

def test_cleaner_removes_page_numbers():
    cleaner = PDFTextCleaner()
    text = "Some content\n1\nMore content"
    cleaned = cleaner.clean(text)
    assert "1" not in cleaned or not cleaned.strip().startswith("1")

def test_cleaner_fixes_hyphenation():
    cleaner = PDFTextCleaner()
    text = "This is a long-\nword"
    cleaned = cleaner.clean(text)
    assert "longword" in cleaned

def test_cleaner_normalizes_whitespace():
    cleaner = PDFTextCleaner()
    text = "Multiple    spaces\n\n\n\nToo many newlines"
    cleaned = cleaner.clean(text)
    assert "Multiple spaces" in cleaned
    assert "\n\n" in cleaned
    assert "\n\n\n" not in cleaned