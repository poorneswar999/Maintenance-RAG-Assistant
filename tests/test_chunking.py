import pytest
from langchain_core.documents import Document

from chunking import split_documents


def test_chunks_and_metadata():
    doc = Document(page_content="belt tension check. " * 100,
                   metadata={"filename": "c.pdf", "document_id": "abc", "page": 3})
    chunks = split_documents([doc], 200, 20)
    assert len(chunks) > 1 and all(len(c.page_content) <= 200 for c in chunks)
    assert chunks[0].metadata["chunk_id"] == "abc-0001"
    assert all(c.metadata["page"] == 3 and c.metadata["filename"] == "c.pdf" for c in chunks)


def test_invalid_settings():
    with pytest.raises(ValueError):
        split_documents([], 100, 100)
