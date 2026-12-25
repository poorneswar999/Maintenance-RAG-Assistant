from streamlit.testing.v1 import AppTest

import config
import embeddings
from conftest import FakeEmbeddings


def test_app_starts_and_indexes_samples(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(embeddings, "get_embeddings", FakeEmbeddings)
    app = AppTest.from_file(str(config.BASE_DIR / "main.py"), default_timeout=60).run()
    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    click("Index the sample documents")
    app.text_area(key="question").input("What are the common causes of conveyor belt vibration?")
    click("Ask")
    assert any("missing" in e.value for e in app.error)   # no API key in tests

    click("Dashboard")
    assert app.metric[0].value == "5"
    click("Documents")
    click("Delete document")
    click("Dashboard")
    assert app.metric[0].value == "4"
    click("History")
    click("About")
