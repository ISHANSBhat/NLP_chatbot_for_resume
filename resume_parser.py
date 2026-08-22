from pathlib import Path

import pdfplumber
import docx

def parse_resume(file_path: str) -> str:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(file_path)
    elif suffix in [".docx", ".doc"]:
        return _parse_docx(file_path)
    elif suffix in [".txt"]:
        return _parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def _parse_pdf(file_path: str) -> str:
    text_chunks = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                text_chunks.append(text)
    return "\n".join(text_chunks)


def _parse_docx(file_path: str) -> str:
    document = docx.Document(file_path)
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())

def _parse_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

    
if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(parse_resume(sys.argv[1])[:1000])
    else:
        print("Usage: python resume_parser.py <resume_file_path>")

            