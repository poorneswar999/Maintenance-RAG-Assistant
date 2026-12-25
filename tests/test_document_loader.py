import pytest
from conftest import make_pdf

from document_loader import DocumentError, load_document, safe_filename, validate


def test_pdf_loading(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf("Inspect the motor bearings"))
    docs = load_document(path, "a.pdf", "id1")
    assert "motor bearings" in docs[0].page_content
    assert docs[0].metadata == {"filename": "a.pdf", "document_id": "id1", "page": 1}


@pytest.mark.parametrize("data", [b"Belt tension", "Belt tension".encode("utf-16"),
                                  "Belt tension \u00b0".encode("cp1252")])
def test_txt_loading_encodings(tmp_path, data):
    path = tmp_path / "a.txt"
    path.write_bytes(data)
    assert "Belt tension" in load_document(path, "a.txt", "id1")[0].page_content


def test_empty_and_invalid_files(tmp_path):
    for name, data in [("a.txt", b""), ("a.exe", b"x"), ("a.pdf", b"not a pdf")]:
        with pytest.raises(DocumentError):
            validate(name, data)
    blank = tmp_path / "blank.txt"
    blank.write_text("   \n")
    with pytest.raises(DocumentError):
        load_document(blank, "blank.txt", "id1")


def test_corrupted_pdf(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(DocumentError):
        load_document(path, "bad.pdf", "id1")


def test_safe_filename():
    assert safe_filename("..\\..\\evil/../pay load.TXT") == "pay load.txt"
