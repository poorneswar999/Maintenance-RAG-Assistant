"""Streamlit entry point:  streamlit run main.py"""
import streamlit as st

import config
from document_loader import DocumentError
from embeddings import EmbeddingError, get_embeddings
from llm_handler import LLMError, answer_question, get_api_key
from logger import get_logger, read_history
from vector_store import VectorStore, VectorStoreError

st.set_page_config(page_title="Maintenance AI Assistant", page_icon="🛠️", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1120px; padding-top: 3rem;}
h1 {font-size: 1.75rem !important; letter-spacing: -.01em;}
h3 {font-size: 1.1rem !important;}
div[class*="st-key-card"] {background: #fff;}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button > div {justify-content: flex-start;}
[data-testid="stMetricValue"] {font-size: 2rem;}
</style>""", unsafe_allow_html=True)

APP_ERRORS = (DocumentError, EmbeddingError, VectorStoreError, LLMError, ValueError)


@st.cache_resource(show_spinner="Loading the embedding model and database…")
def load_store() -> VectorStore:
    return VectorStore(get_embeddings())


def safe_markdown(text: str) -> str:
    """Keep formatting but disable links and images in model output."""
    return text.replace("![", "[").replace("](", "] (")


def show_sources(chunks: list[dict]) -> None:
    sources = sorted({f"{c['filename']}" + (f", page {c['page']}" if c["page"] else "")
                      for c in chunks})
    st.markdown("\n".join(f"- {s}" for s in sources))


try:
    store = load_store()
    documents = store.list_documents()
except (EmbeddingError, VectorStoreError) as error:
    st.error(str(error))
    st.stop()

PAGES = {"Ask assistant": ":material/forum:", "Dashboard": ":material/dashboard:",
         "Documents": ":material/folder_open:", "History": ":material/history:"}


def go(page: str) -> None:
    st.session_state.page = page


def card(key: str):
    return st.container(border=True, key=f"card_{key}")


def header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


st.session_state.setdefault("page", "Ask assistant")
st.session_state.setdefault("uploader_key", 0)

with st.sidebar:
    st.markdown("## :material/precision_manufacturing: Maintenance AI")
    st.caption("Document-based assistant")
    for name, icon in PAGES.items():
        st.button(name, icon=icon, key=f"nav_{name}", width="stretch", on_click=go, args=(name,),
                  type="primary" if st.session_state.page == name else "tertiary")
    st.divider()
    with st.expander("Retrieval settings", icon=":material/tune:"):
        chunk_size = st.slider("Chunk size", 200, 2000, config.CHUNK_SIZE, 50)
        overlap = st.slider("Chunk overlap", 0, 190, config.CHUNK_OVERLAP, 10)
        top_k = st.slider("Chunks to retrieve", 1, 10, config.TOP_K)
        min_similarity = st.slider("Minimum similarity", 0.0, 0.8, config.MIN_SIMILARITY, 0.05)
        st.caption("Rebuild the index to apply chunk changes to existing files.")
    try:
        get_api_key()
        key_error = None
        st.badge("Groq key configured", icon=":material/check_circle:", color="green")
    except LLMError as error:
        key_error = str(error)
        st.badge("Groq key missing", icon=":material/error:", color="orange")


def index_files(files: list[tuple[str, bytes]]) -> None:
    report = []
    with st.spinner("Extracting, chunking and embedding…"):
        for name, data in files:
            try:
                report.append(store.add_file(name, data, chunk_size, overlap))
            except APP_ERRORS as error:
                report.append(f"{name}: {error}")
    st.session_state.report = report
    st.session_state.uploader_key += 1
    st.rerun()


def index_samples() -> None:
    index_files([(p.name, p.read_bytes()) for p in sorted(config.DOCUMENTS_DIR.glob("*.txt"))])


def use_example(text: str) -> None:
    st.session_state.question = text
    st.session_state.pop("answer", None)


def clear_question() -> None:
    use_example("")


def ask_page() -> None:
    header("Maintenance Document-Based AI Assistant",
           "AI-powered maintenance knowledge retrieval using RAG.")
    if key_error:
        st.warning(key_error)
    if not documents:
        with card("empty"):
            st.subheader("Add documents to get started")
            st.write("Upload your own manuals, or try the five illustrative samples.")
            left, right = st.columns(2)
            left.button("Upload documents", type="primary", width="stretch",
                        on_click=go, args=("Documents",))
            if right.button("Index the sample documents", width="stretch"):
                index_samples()
        return

    with card("ask"):
        st.text_area("Your maintenance question", key="question", height=90,
                     max_chars=config.MAX_QUESTION_CHARS,
                     placeholder="Why is my industrial motor overheating?")
        left, middle, _ = st.columns([1, 1, 4])
        asked = left.button("Ask", type="primary", width="stretch", icon=":material/send:")
        middle.button("Clear", width="stretch", on_click=clear_question)

    if asked:
        st.session_state.pop("answer", None)
        try:
            with st.spinner("Searching documents and writing the answer…"):
                st.session_state.answer = answer_question(
                    store, st.session_state.question, top_k, min_similarity)
        except APP_ERRORS as error:
            st.error(str(error))
        except Exception as error:  # last resort: no traceback in the UI
            get_logger().error("Unexpected error: %s", error)
            st.error("Something went wrong. See logs/application.log.")

    answer = st.session_state.get("answer")
    if not answer:
        st.caption("Example questions")
        columns = st.columns(3)
        for column, text in zip(columns, (
                "Why does a conveyor belt vibrate?",
                "What to check if a motor overheats?",
                "Why are temperature readings incorrect?")):
            column.button(text, width="stretch", on_click=use_example, args=(text,))
        return

    main_col, side_col = st.columns([2, 1], gap="medium")
    with main_col:
        with card("answer"):
            if answer.supported:
                st.badge("Answer from your documents", color="blue")
            else:
                st.badge("Not found in documents", color="orange")
            st.text(answer.question)
            st.divider()
            st.markdown(safe_markdown(answer.text))
    with side_col:
        with card("sources"):
            st.subheader("Sources searched")
            if answer.chunks:
                show_sources([vars(c) for c in answer.chunks])
            else:
                st.caption("No passage was similar enough.")
    if answer.chunks:
        st.subheader("Retrieved passages")
        for number, chunk in enumerate(answer.chunks, 1):
            page = f", page {chunk.page}" if chunk.page else ""
            score = f" (similarity {chunk.score:.2f})" if chunk.score is not None else ""
            with st.expander(f"{number}. {chunk.filename}{page}{score}"):
                st.text(chunk.text)
                st.caption(f"Chunk ID {chunk.chunk_id}")


def dashboard_page() -> None:
    header("Dashboard", "Knowledge base and usage at a glance.")
    history = read_history()
    unanswered = sum(not e["supported"] for e in history)
    values = [("Indexed documents", len(documents)), ("Chunks stored", store.count()),
              ("Questions asked", len(history)), ("Not found in documents", unanswered)]
    for column, (label, value) in zip(st.columns(4), values):
        with column, card(f"metric_{label.split()[0]}"):
            st.metric(label, value)
    left, right = st.columns(2, gap="medium")
    with left, card("how"):
        st.subheader("How it works")
        st.markdown("1. Documents are split and embedded on your computer.\n"
                    "2. The passages closest to your question are retrieved.\n"
                    "3. The model answers from those passages, or says it does not know.\n"
                    "4. You check the answer against the source text.")
    with right, card("recent"):
        st.subheader("Recent questions")
        if not history:
            st.caption("No questions yet.")
        for entry in reversed(history[-5:]):
            st.text(entry["question"][:70])


def documents_page() -> None:
    header("Documents", "Upload, review and remove the files the assistant can use.")
    with card("upload"):
        uploads = st.file_uploader("PDF or TXT files, up to 10 MB each", type=["pdf", "txt"],
                                   accept_multiple_files=True,
                                   key=f"uploads_{st.session_state.uploader_key}")
        left, right, _ = st.columns([2, 2, 3])
        if left.button("Process documents", type="primary", disabled=not uploads, width="stretch"):
            index_files([(f.name, f.getvalue()) for f in uploads])
        if right.button("Index the sample documents", width="stretch"):
            index_samples()
    for item in st.session_state.get("report", []):
        if isinstance(item, str):
            st.error(item)
        elif item.status == "duplicate":
            st.info(f"{item.filename}: already indexed, skipped.")
        else:
            with st.expander(f"{item.filename}: indexed, {item.pages} page(s), "
                             f"{item.chunks} chunks", icon=":material/check_circle:"):
                st.caption("Extracted text")
                st.text(item.text_preview)
                for number, chunk in enumerate(item.chunk_preview, 1):
                    st.caption(f"Chunk {number}")
                    st.text(chunk)

    st.subheader("Knowledge base")
    if not documents:
        st.info("Nothing indexed yet.")
        return
    for doc in documents:
        with card(f"doc_{doc['document_id']}"):
            name, size, action = st.columns([5, 2, 1], vertical_alignment="center")
            name.text(doc["filename"])
            size.caption(f"{doc['chunks']} chunks")
            with action.popover("Delete", width="stretch"):
                st.write("Remove this file and its vectors?")
                if st.button("Delete document", key=f"del_{doc['document_id']}"):
                    try:
                        store.delete_document(doc["document_id"])
                        st.session_state.flash = f"Deleted {doc['filename']}."
                        st.session_state.pop("report", None)
                        st.session_state.pop("answer", None)
                        st.rerun()
                    except VectorStoreError as error:
                        st.error(str(error))
    if st.button("Rebuild vector database", icon=":material/refresh:"):
        try:
            with st.spinner("Rebuilding…"):
                total = store.rebuild(chunk_size, overlap)
            st.session_state.flash = f"Rebuilt the database with {total} chunks."
            st.rerun()
        except APP_ERRORS as error:
            st.error(str(error))


def history_page() -> None:
    header("Retrieval history", "The 50 most recent questions.")
    history = read_history()
    if not history:
        st.info("Your questions and answers will appear here.")
    for entry in reversed(history[-50:]):
        with st.expander(f"{entry['timestamp'][:16].replace('T', ' ')} UTC: {entry['question'][:80]}"):
            st.text(entry["question"])
            st.markdown(safe_markdown(entry["answer"]))
            if entry["chunks"]:
                st.caption("Retrieved sources")
                show_sources(entry["chunks"])

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))
{"Ask assistant": ask_page, "Dashboard": dashboard_page, "Documents": documents_page,
 "History": history_page}[st.session_state.page]()
