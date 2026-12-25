"""Split loaded documents into overlapping chunks."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def split_documents(documents: list[Document], chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Document]:
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk size must be positive and larger than the overlap.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = [c for c in splitter.split_documents(documents) if c.page_content.strip()]
    for number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['document_id']}-{number:04d}"
    return chunks
