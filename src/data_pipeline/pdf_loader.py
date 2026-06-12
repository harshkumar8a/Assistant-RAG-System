import pdfplumber
from src.interfaces import DocumentLoader


class PDFLoader(DocumentLoader):
    def load(self, file_path: str) -> str:
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                # Extract tables if present
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        text += " | ".join([str(cell) for cell in row if cell]) + "\n"
                # Extract text with layout preservation
                text += page.extract_text() or ""
                text += "\n"
        return text