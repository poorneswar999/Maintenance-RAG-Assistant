import json
from pathlib import Path

import pytest

import config
from retriever import retrieve
from vector_store import VectorStore
from conftest import FakeEmbeddings, make_pdf

DATASET = json.loads((Path(__file__).parent / "sample_dataset.json").read_text())


def test_indexing_duplicates_and_persistence(store):
    first = store.add_file("m.txt", b"Motor bearing inspection")
    assert first.status == "indexed" and first.chunks == 1
    assert store.add_file("copy.txt", b"Motor bearing inspection").status == "duplicate"
    assert VectorStore(FakeEmbeddings()).count() == 1   # reopened from disk


def test_delete_and_rebuild(store):
    store.add_file("m.txt", ("Motor bearing inspection. " * 40).encode())
    store.add_file("p.pdf", make_pdf("Conveyor belt tension"))
    before = store.count()
    assert store.rebuild(200, 20) > before
    for doc in store.list_documents():
        store.delete_document(doc["document_id"])
    assert store.count() == 0 and not any(config.UPLOADS_DIR.iterdir())


@pytest.mark.parametrize("case", DATASET["supported"])
def test_relevant_retrieval(sample_store, case):
    results = retrieve(sample_store, case["question"])
    assert case["expected_source"] in [r.filename for r in results]
    assert len(results) <= 4 and all(r.score is not None for r in results)


def test_empty_database(store):
    assert retrieve(store, "motor overheating") == []
