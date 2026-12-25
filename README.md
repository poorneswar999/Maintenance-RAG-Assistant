# Maintenance Document-Based AI Assistant Using Retrieval-Augmented Generation (RAG)

Upload maintenance documents (PDF/TXT), ask questions, and get answers grounded in those documents, with the source text shown so you can check them.

## Problem statement
Maintenance knowledge is scattered across long documents, so finding the right page takes time. A general chatbot may invent procedures or specifications, which is unsafe.

## Objectives
Retrieve relevant passages first, answer only from them, show sources, refuse unsupported questions and keep a log.

## Features
- Multiple PDF/TXT uploads with type, size and content checks
- Duplicate detection (by file content), delete and rebuild
- Persistent ChromaDB index; configurable chunk size, overlap, top-k and minimum similarity
- Answers with sources, page numbers (PDF), retrieved chunks and similarity scores
- Fallback answer when the documents do not cover a question
- JSON question history and application log, with API key redaction

## Technology stack
Python, LangChain (PyPDFLoader, TextLoader, RecursiveCharacterTextSplitter, ChatGroq), HuggingFace `all-MiniLM-L6-v2`, ChromaDB, Groq `openai/gpt-oss-120b`, Streamlit, python-dotenv, pytest.

## System architecture
```
Upload -> document_loader -> chunking -> embeddings -> vector_store (ChromaDB)
                                                             |
Question -> retriever (top 4 + similarity filter) <----------+
                 |-- nothing relevant --> fallback (no LLM call)
                 '-> llm_handler (Groq) -> answer + sources -> logger
```

## RAG workflow
**Embeddings** turn text into lists of numbers (vectors) that represent meaning, so texts about similar things have similar vectors. Documents and questions use the same model. The question's vector is compared with the stored chunk vectors (cosine similarity). The closest chunks are placed in a prompt, and the LLM is told to answer only from them.

## Role of LangChain
LangChain connects the parts: loaders, splitter, embedding and Chroma wrappers, the retriever interface, the prompt template and the Groq chat model.

## Folder structure
```
main.py             Streamlit interface      retriever.py    similarity search
config.py           settings                 llm_handler.py  prompt, Groq, pipeline
document_loader.py  validation and loading   logger.py       app and question logs
chunking.py         text splitting           documents/      5 sample documents
embeddings.py       HuggingFace model        tests/          pytest tests and dataset
vector_store.py     ChromaDB management      sample_outputs/ expected behaviour
.streamlit/         theme, upload limit      vector_db/, logs/, uploads/  runtime data
```

## Requirements
Windows 10/11, VS Code, 64-bit Python 3.11 or 3.12, a free Groq API key, several GB of free disk space, and internet access (first run downloads the embedding model, and every answer calls Groq).

## Windows setup
Extract the ZIP, open the `maintenance-rag-assistant` folder in VS Code, then open a terminal (Terminal > New Terminal).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy .env.example .env
```
If PowerShell blocks activation, open a **Command Prompt** terminal and run `.venv\Scripts\activate.bat` (use `copy .env.example .env`).

## Groq API key
Create a key at https://console.groq.com, then edit `.env`:
```
GROQ_API_KEY=your_groq_api_key
```
Never commit or share `.env`.

## Run
```powershell
streamlit run main.py
```
Open http://localhost:8501. The first start can take a few minutes while the model downloads.

## Using the app
1. **Documents:** upload files and press *Process documents*, or press *Index the sample documents*.
2. **Ask assistant:** type a question and press *Ask*. Expand the chunks to verify the answer.
3. **History:** review past questions.

Rebuild after changing chunk settings. To replace a revised document, delete the old version first.

## Sample questions
Supported: common causes of conveyor belt vibration? What should be inspected when a motor overheats? Causes of incorrect temperature sensor readings? What is preventive maintenance? General electrical safety precautions?

Unsupported: Who invented the telephone? What is today's weather? Exact operating temperature of a particular motor model? Manufacturer's recommended lubrication interval?

Unsupported questions should return: *I don't know based on the provided maintenance documents.*

## Screenshots
_Placeholder: Dashboard_ | _Placeholder: Document management_ | _Placeholder: Answer with sources_


## Testing
```powershell
pytest -q
```
Tests use real ChromaDB, a simple offline stand-in for the embedding model and a fake LLM. No API key or download is needed. They check the code, **not** the answer quality of the real models.

## Limitations
- The minimum similarity (0.20) is a starting value that has not been tuned against the real embedding model. Lower it if valid questions are refused; raise it if unrelated text is retrieved.
- Refusing unsupported questions that are on a related topic depends on the LLM following its instructions. Grounding and prompt injection defences reduce risk but cannot guarantee it.
- "Sources searched" lists what was sent to the model, not proof that each one was used.
- No OCR for scanned PDFs; tables and diagrams may extract poorly. Each question is independent (no chat memory).
- Single user, local use, no login. Retrieved text and questions are sent to Groq.
- `langchain-community` (needed for the required loaders) is being sunset and shows a deprecation warning.
- Sample documents are illustrative. Do not use them for real maintenance work.

## Future enhancements
OCR, hybrid keyword and vector search, reranking, chat memory, per-document filters, answer evaluation and user accounts.

## Troubleshooting
- **Model will not load:** check internet or proxy access to huggingface.co.
- **Torch DLL error:** install the latest Microsoft Visual C++ Redistributable.
- **Database will not open:** stop the app, delete `vector_db`, process documents again.

## License
MIT. See `LICENSE`.
