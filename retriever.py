"""Similarity search exposed as a LangChain retriever that keeps scores."""
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

import config
from vector_store import VectorStore, VectorStoreError
from logger import get_logger


@dataclass
class RetrievedChunk:
    text: str
    filename: str
    page: int | None
    chunk_id: str
    score: float | None      # cosine similarity, higher is closer


class ScoredRetriever(BaseRetriever):
    store: VectorStore
    k: int = config.TOP_K
    min_similarity: float = config.MIN_SIMILARITY

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        results = []
        for doc, distance in self.store.db.similarity_search_with_score(query, k=self.k):
            similarity = 1.0 - float(distance)   # collection uses cosine distance
            if similarity >= self.min_similarity:
                doc.metadata["score"] = round(similarity, 4)
                results.append(doc)
        return results


def retrieve(store: VectorStore, question: str, k: int = config.TOP_K,
             min_similarity: float = config.MIN_SIMILARITY) -> list[RetrievedChunk]:
    try:
        if store.count() == 0:
            return []
        docs = ScoredRetriever(store=store, k=k, min_similarity=min_similarity).invoke(question)
    except Exception as exc:
        get_logger().error("Retrieval failed: %s", exc)
        raise VectorStoreError("Search failed. Try rebuilding the vector database.") from exc
    return [RetrievedChunk(d.page_content, d.metadata["filename"], d.metadata.get("page"),
                           d.metadata["chunk_id"], d.metadata.get("score")) for d in docs]
