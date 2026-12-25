"""Validate uploaded files and load them with LangChain loaders."""
import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

import config


class DocumentError(Exception):
    """A problem with a file that can be shown to the user."""


def safe_filename(name: str) -> str:
    """Drop directory parts and unusual characters (handles / and \\)."""
    base = name.replace("\\", "/").split("/")[-1]
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9 _\-.]", "_", stem).strip(" .")[:80] or "document"
    return f"{stem}{re.sub(r'[^a-z.]', '', suffix)}"


def document_id(data: bytes) -> str:
    """Identical content always gets the same ID, which prevents duplicates."""
    return hashlib.sha256(data).hexdigest()[:16]


def validate(name: str, data: bytes) -> None:
    suffix = Path(name).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise DocumentError(f"{name}: unsupported file type. Upload PDF or TXT files.")
    if not data:
        raise DocumentError(f"{name}: the file is empty.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{name}: larger than the {config.MAX_FILE_MB} MB limit.")
    if suffix == ".pdf" and b"%PDF-" not in data[:1024]:
        raise DocumentError(f"{name}: this is not a valid PDF file.")


def _text_encoding(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        candidates = ["utf-16"]
    elif b"\x00" in data:
        raise DocumentError(f"{path.name}: looks like a binary file, not text.")
    else:
        candidates = ["utf-8-sig", "cp1252"]
    for encoding in candidates:
        try:
            data.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise DocumentError(f"{path.name}: unreadable text encoding. Save the file as UTF-8.")


def load_document(path: Path, filename: str, doc_id: str) -> list[Document]:
    """Return one Document per PDF page, or one for a TXT file."""
    is_pdf = path.suffix.lower() == ".pdf"
    try:
        if is_pdf:
            pages = PyPDFLoader(str(path)).load()
        else:
            pages = TextLoader(str(path), encoding=_text_encoding(path)).load()
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{filename}: could not be read. It may be corrupted or encrypted.") from exc

    documents = []
    for page in pages:
        if not page.page_content.strip():
            continue
        metadata = {"filename": filename, "document_id": doc_id}
        if is_pdf:
            metadata["page"] = int(page.metadata.get("page", 0)) + 1  # 1-based
        documents.append(Document(page_content=page.page_content, metadata=metadata))
    if not documents:
        hint = " Scanned PDFs need OCR, which is not supported." if is_pdf else ""
        raise DocumentError(f"{filename}: no text found.{hint}")
    return documents
