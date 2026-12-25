import hashlib
import math
import re
import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402

STOPWORDS = set("a an and are be does for how i in is it my of on or should the to what when who why with".split())


class FakeEmbeddings(Embeddings):
    """Deterministic word-hashing vectors: offline stand-in for MiniLM."""

    def embed_query(self, text):
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            if word not in STOPWORDS:
                vector[int(hashlib.md5(word.rstrip("s").encode()).hexdigest(), 16) % 256] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    """Tests never touch the real database, logs or .env."""
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "VECTOR_DIR", tmp_path / "vector_db")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(config, "RETRIEVAL_LOG", tmp_path / "logs" / "retrieval_logs.json")
    monkeypatch.setattr(config, "APP_LOG", tmp_path / "logs" / "application.log")
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture
def store():
    from vector_store import VectorStore
    return VectorStore(FakeEmbeddings())


@pytest.fixture
def sample_store(store):
    for path in sorted(config.DOCUMENTS_DIR.glob("*.txt")):
        store.add_file(path.name, path.read_bytes())
    return store


def make_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, xref)
    return bytes(out)
