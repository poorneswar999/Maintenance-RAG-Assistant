"""Persistent ChromaDB index: add, list, delete and rebuild documents."""
import shutil
from dataclasses import dataclass

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import config
from chunking import split_documents
from document_loader import (DocumentError, document_id, load_document, safe_filename,
                             validate)
from logger import get_logger


class VectorStoreError(Exception):
    pass


@dataclass
class IndexResult:
    filename: str
    status: str                 # "indexed" or "duplicate"
    pages: int = 0
    chunks: int = 0
    text_preview: str = ""
    chunk_preview: tuple = ()


class VectorStore:
    def __init__(self, embeddings: Embeddings):
        try:
            config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
            self.embeddings = embeddings
            self.db = self._open()
        except Exception as exc:
            get_logger().error("ChromaDB could not be opened: %s", exc)
            raise VectorStoreError(
                "The vector database could not be opened. Close other copies of the app. If it "
                "is damaged, delete the vector_db folder and process your documents again."
            ) from exc

    def _open(self) -> Chroma:
        return Chroma(collection_name=config.COLLECTION_NAME,
                      embedding_function=self.embeddings,
                      persist_directory=str(config.VECTOR_DIR),
                      collection_metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return len(self.db.get(include=[])["ids"])

    def list_documents(self) -> list[dict]:
        found: dict[str, dict] = {}
        for meta in self.db.get(include=["metadatas"])["metadatas"]:
            doc = found.setdefault(meta["document_id"], {
                "document_id": meta["document_id"], "filename": meta["filename"], "chunks": 0})
            doc["chunks"] += 1
        return sorted(found.values(), key=lambda d: d["filename"].lower())

    def add_file(self, name: str, data: bytes, chunk_size: int = config.CHUNK_SIZE,
                 chunk_overlap: int = config.CHUNK_OVERLAP) -> IndexResult:
        """Validate, store, chunk, embed and index one file."""
        filename = safe_filename(name)
        validate(filename, data)
        doc_id = document_id(data)
        if self.db.get(where={"document_id": doc_id}, include=[])["ids"]:
            return IndexResult(filename, "duplicate")

        folder = config.UPLOADS_DIR / doc_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        try:
            path.write_bytes(data)
            pages = load_document(path, filename, doc_id)
            chunks = split_documents(pages, chunk_size, chunk_overlap)
            self._add(chunks)
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            get_logger().error("Indexing failed for %s: %s", filename, exc)
            if isinstance(exc, (DocumentError, ValueError)):
                raise
            raise VectorStoreError(f"{filename}: could not be saved to the database.") from exc
        get_logger().info("Indexed %s (%d chunks)", filename, len(chunks))
        return IndexResult(filename, "indexed", len(pages), len(chunks),
                           pages[0].page_content[:800],
                           tuple(c.page_content for c in chunks[:3]))

    def _add(self, chunks: list[Document]) -> None:
        self.db.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])

    def delete_document(self, doc_id: str) -> None:
        try:
            self.db.delete(where={"document_id": doc_id})
        except Exception as exc:
            get_logger().error("Delete failed: %s", exc)
            raise VectorStoreError("The document could not be deleted.") from exc
        shutil.rmtree(config.UPLOADS_DIR / doc_id, ignore_errors=True)
        get_logger().info("Deleted document %s", doc_id)

    def rebuild(self, chunk_size: int = config.CHUNK_SIZE,
                chunk_overlap: int = config.CHUNK_OVERLAP) -> int:
        """Re-chunk and re-embed every stored file. Returns the chunk count."""
        # Read everything first, so a bad file or setting leaves the index untouched.
        chunks: list[Document] = []
        for doc in self.list_documents():
            path = config.UPLOADS_DIR / doc["document_id"] / doc["filename"]
            if not path.is_file():
                raise VectorStoreError(
                    f"Stored copy of {doc['filename']} is missing. Delete it and upload it again.")
            pages = load_document(path, doc["filename"], doc["document_id"])
            chunks += split_documents(pages, chunk_size, chunk_overlap)
        try:
            if chunks:
                self.embeddings.embed_documents([chunks[0].page_content])  # fail early
            self.db.delete_collection()
            self.db = self._open()
            if chunks:
                self._add(chunks)
        except Exception as exc:
            get_logger().error("Rebuild failed: %s", exc)
            raise VectorStoreError("Rebuild failed. Your files are kept in uploads/.") from exc
        get_logger().info("Rebuilt index with %d chunks", len(chunks))
        return len(chunks)
