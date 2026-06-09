"""
src/data_pipeline/cleaner.py

Text cleaning for PDF-extracted content.
Handles typical PDF artifacts: headers, footers, orphaned hyphens, excessive whitespace.
"""

import re
from typing import List, Optional

from src.interfaces import TextCleaner


class PDFTextCleaner(TextCleaner):
    """
    Clean text extracted from PDFs (via pdfplumber or pypdf).
    
    Features:
    - Remove common header/footer patterns (page numbers, repeating titles)
    - Normalize line breaks and spaces
    - Fix broken hyphenated words across lines
    - Remove non-printable characters
    - Optionally detect and reflow multi-column text (basic)
    """
    
    def __init__(self,
                 remove_headers_footers: bool = True,
                 fix_hyphenation: bool = True,
                 normalize_whitespace: bool = True,
                 remove_non_printable: bool = True,
                 merge_columns: bool = False):
        self.remove_headers_footers = remove_headers_footers
        self.fix_hyphenation = fix_hyphenation
        self.normalize_whitespace = normalize_whitespace
        self.remove_non_printable = remove_non_printable
        self.merge_columns = merge_columns
        
        # Common patterns for headers/footers (page numbers, copyright lines, etc.)
        self.header_footer_patterns = [
            r'^\s*\d+\s*$',                     # standalone page number
            r'^\s*page\s+\d+\s*$',              # "page 1"
            r'^\s*©\s+\d{4}\s+.*$',             # copyright line
            r'^\s*confidential\s*$',            # "confidential"
            r'^\s*draft\s*$',                   # "draft"
            r'^\s*[\-\=]{10,}\s*$',             # separator lines
            r'^\s*\|\s*\d+\s*\|\s*$',           # "| 123 |"
        ]
    
    def clean(self, text: str) -> str:
        """Apply all enabled cleaning steps in sequence."""
        if not text:
            return ""
        
        # Step 1: remove non-printable characters (keep newlines and tabs)
        if self.remove_non_printable:
            text = self._remove_non_printable(text)
        
        # Step 2: split into lines for line-based cleaning
        lines = text.splitlines()
        
        # Step 3: remove header/footer lines
        if self.remove_headers_footers:
            lines = self._remove_header_footer_lines(lines)
        
        # Step 4: fix hyphenation (join words broken by newline)
        if self.fix_hyphenation:
            lines = self._fix_hyphenation(lines)
        
        # Step 5: optional column merging (very basic)
        if self.merge_columns:
            lines = self._merge_columns(lines)
        
        # Step 6: reassemble and normalize whitespace
        cleaned = "\n".join(lines)
        
        if self.normalize_whitespace:
            cleaned = self._normalize_whitespace(cleaned)
        
        return cleaned.strip()
    
    def _remove_non_printable(self, text: str) -> str:
        """Remove control characters except newline, tab, carriage return."""
        # Keep \n, \r, \t; remove others (ASCII 0-31 except 9,10,13)
        return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    def _remove_header_footer_lines(self, lines: List[str]) -> List[str]:
        """Filter out lines that match known header/footer patterns."""
        filtered = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                filtered.append(line)  # keep empty lines? we might keep them for now
                continue
            is_header_footer = False
            for pattern in self.header_footer_patterns:
                if re.match(pattern, stripped, re.IGNORECASE):
                    is_header_footer = True
                    break
            if not is_header_footer:
                filtered.append(line)
        return filtered
    
    def _fix_hyphenation(self, lines: List[str]) -> List[str]:
        """
        Join words that were split with a hyphen at end of line.
        Example: "This is a long-\nword" -> "This is a longword"
        Also handles spaces: "long- \nword" -> "longword"
        """
        fixed = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.rstrip()
            # Check if line ends with a hyphen (maybe followed by spaces)
            if stripped.endswith('-') or stripped.endswith('-\t'):
                # Remove the trailing hyphen
                base = stripped.rstrip('-').rstrip()
                # Look at next line to join
                if i + 1 < len(lines):
                    next_line = lines[i + 1].lstrip()
                    # Join without space
                    joined = base + next_line
                    fixed.append(joined)
                    i += 2  # skip next line
                    continue
            fixed.append(line)
            i += 1
        return fixed
    
    def _merge_columns(self, lines: List[str]) -> List[str]:
        """
        Very naive column merging for two-column layouts.
        Assumes alternating left-right lines. This is a heuristic; for production,
        use layout analysis (e.g., pdfplumber's `extract_text(layout=True)`).
        """
        # This is a placeholder – actual column merging is complex.
        # For most RAG systems, running without column merging is fine.
        # Better to rely on pdfplumber's layout extraction at load time.
        return lines
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Replace multiple spaces with single space,
        replace multiple newlines with double newline (preserve paragraphs),
        strip leading/trailing spaces.
        """
        # Replace tabs and multiple spaces
        text = re.sub(r'[ \t]+', ' ', text)
        # Replace three or more newlines with two (paragraph break)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()


# Optional: a simpler minimal cleaner if you don't need all features
class MinimalCleaner(TextCleaner):
    """Only removes non-printable characters and normalizes whitespace."""
    def clean(self, text: str) -> str:
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()