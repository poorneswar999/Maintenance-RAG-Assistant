# 🛠️ Maintenance Document-Based AI Assistant Using RAG

An AI-powered maintenance assistant that retrieves relevant information from maintenance documents and generates answers using Retrieval-Augmented Generation (RAG).

Users can upload PDF and TXT maintenance documents, ask questions, and receive document-grounded answers with source references.

## 📌 Project Overview

Maintenance information is often stored in large technical documents, making it difficult to find relevant information quickly.

Traditional AI chatbots may generate answers using general knowledge, which can result in unsupported technical information.

This project solves that problem by implementing a Retrieval-Augmented Generation (RAG) pipeline.

Instead of directly asking an LLM to answer a question, the system first retrieves relevant information from the uploaded maintenance documents and then generates an answer based on the retrieved content.

If the required information is not available in the documents, the assistant responds:

"I don't know based on the provided maintenance documents."

## 🎯 Objectives

- Build a document-based AI assistant for maintenance-related queries.
- Support PDF and TXT document uploads.
- Extract and split documents into smaller text chunks.
- Generate embeddings using a HuggingFace model.
- Store embeddings in a ChromaDB vector database.
- Retrieve relevant document chunks using similarity search.
- Generate answers using a Groq-hosted LLM.
- Display source documents and retrieved passages.
- Avoid unsupported answers when information is unavailable.
- Maintain question history and application logs.

## ✨ Features

- **Document Upload:** Upload multiple PDF and TXT files.
- **Document Processing:** Extract and split document content into chunks.
- **Embedding Generation:** Convert text into numerical vector representations.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Search:** Retrieve relevant passages based on question meaning.
- **AI Answer Generation:** Generate context-based answers using Groq.
- **Source References:** Display source filenames, PDF page numbers and retrieved text.
- **Unsupported Question Handling:** Return a fallback response when relevant information is not found.
- **Duplicate Detection:** Avoid indexing identical document content again.
- **Document Management:** Review, delete and rebuild the document index.
- **Question History:** Maintain a record of previous questions and answers.
- **Dashboard:** Display indexed documents, stored chunks and question statistics.

## 🏗️ System Architecture

```text
          MAINTENANCE DOCUMENTS
             PDF / TXT Files
                   |
                   v
           Document Loader
                   |
                   v
             Text Chunking
                   |
                   v
          HuggingFace Embeddings
                   |
                   v
              ChromaDB
           Vector Database
                   |
                   |
USER QUESTION     |
      |            |
      v            |
Question Embedding |
      |            |
      v            |
  Similarity Search
      |
      v
 Retrieve Relevant Chunks
      |
      v
 Similarity Threshold Check
      |
      v
   Relevant Context
      |
      v
     Groq LLM
      |
      v
  Context-Based Answer
      |
      v
 Display Answer + Sources
```

## 🔄 RAG Workflow

**1. Document Loading**

The system loads maintenance documents using LangChain document loaders.

**2. Text Chunking**

Large documents are divided into smaller chunks using RecursiveCharacterTextSplitter.

Default configuration:
- Chunk Size: 500
- Chunk Overlap: 50

**3. Embedding Generation**

The HuggingFace `sentence-transformers/all-MiniLM-L6-v2` model converts document chunks into vector embeddings.

**4. Vector Storage**

ChromaDB stores the embeddings and associated document metadata.

**5. Information Retrieval**

When a user asks a question, the system performs semantic similarity search and retrieves up to four relevant chunks by default.

**6. Answer Generation**

The retrieved chunks are passed to the Groq LLM with instructions to answer only from the provided context.

**7. Source Display**

The application displays the generated answer along with the source documents and retrieved passages.

## 🧰 Technology Stack

| Technology | Usage |
|---|---|
| Python | Backend programming |
| Streamlit | Frontend and dashboard |
| LangChain | RAG pipeline integration |
| HuggingFace | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Vector database |
| Groq API | LLM inference |
| openai/gpt-oss-120b | Language model |
| PyPDF | PDF document extraction |
| Pytest | Unit testing |

## 📂 Project Structure

```text
maintenance-rag-assistant/
│
├── main.py                 # Streamlit application
├── config.py               # Application configuration
├── document_loader.py      # PDF and TXT document loading
├── chunking.py             # Document text splitting
├── embeddings.py            # HuggingFace embeddings
├── vector_store.py         # ChromaDB operations
├── retriever.py            # Semantic similarity retrieval
├── llm_handler.py          # Groq LLM and answer generation
├── logger.py               # Application and question logging
│
├── documents/              # Sample maintenance documents
│   ├── conveyor_maintenance.txt
│   ├── electrical_safety.txt
│   ├── motor_maintenance.txt
│   ├── preventive_maintenance.txt
│   └── sensor_troubleshooting.txt
│
├── vector_db/              # Persistent vector database
├── logs/                   # Application and retrieval logs
├── sample_outputs/         # Sample output data
├── tests/                  # Unit test cases
│
├── .streamlit/             # Streamlit configuration
├── .env.example            # Environment variable template
├── .gitignore
├── requirements.txt        # Python dependencies
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11 or 3.12
- Visual Studio Code
- Git
- Internet connection
- Groq API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/poorneswar999/Maintenance-RAG-Assistant.git
```

### Step 2: Navigate to the Project

```bash
cd Maintenance-RAG-Assistant
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure Groq API Key

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### Step 7: Run the Application

```bash
streamlit run main.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The first run may take additional time because the HuggingFace embedding model needs to be downloaded.

## 🖥️ How to Use the Application

**1. Ask Assistant**

Enter a maintenance-related question and receive an answer based on indexed documents.

**2. Documents**

- Upload PDF or TXT files.
- Process documents.
- Index the five sample maintenance documents.
- Review extracted text and chunks.
- Remove documents or rebuild the index.

**3. Dashboard**

View:
- Number of indexed documents.
- Number of stored chunks.
- Total questions asked.
- Questions not answered from available documents.

**4. History**

Review previously asked questions and their results.

**5. Retrieval Settings**

Adjust:
- Chunk size.
- Chunk overlap.
- Number of chunks retrieved.
- Minimum similarity threshold.

Rebuild the index after changing chunk settings to apply them to existing documents.

## 💡 Example Questions

**Supported Questions**

- Why does a conveyor belt vibrate?
- What should be checked if an industrial motor overheats?
- What are the common causes of incorrect temperature sensor readings?
- What is preventive maintenance?
- What are general electrical safety precautions?

**Unsupported Questions**

- Who invented the telephone?
- What is today's weather?
- What is the exact operating temperature of a specific motor model?
- What is the manufacturer's recommended lubrication interval?

For unsupported questions, the assistant returns:

```text
I don't know based on the provided maintenance documents.
```

## 🧪 Testing

Run the project tests using:

```bash
pytest -q
```

The test suite checks document loading, chunking, retrieval, LLM handling and application functionality.

Tests use an offline embedding stand-in and a fake LLM. They do not require a Groq API key or downloading the real embedding model.

## 🔐 Security and Reliability

- API keys are stored in environment variables.
- Uploaded files are validated by file type and size.
- Duplicate documents are detected.
- Retrieved content is treated as reference data, not trusted instructions.
- The LLM is instructed not to invent maintenance procedures or specifications.
- Unsupported questions receive a fallback response.
- Application errors and retrieval interactions are logged.

## ⚠️ Limitations

- Scanned PDFs are not supported because OCR is not implemented.
- Tables and diagrams in PDFs may not extract correctly.
- Answer quality depends on document quality and retrieval relevance.
- The similarity threshold is configurable and may require tuning.
- Each question is independent; conversational memory is not implemented.
- Retrieved text and user questions are sent to Groq for answer generation.
- The application is designed for single-user local usage and is not a production maintenance system.
- Sample maintenance documents are illustrative and should not be used as the sole basis for real maintenance decisions.

## 🚀 Future Enhancements

- OCR support for scanned documents.
- Hybrid keyword and vector search.
- Advanced reranking of retrieved chunks.
- Conversational memory.
- User authentication and role management.
- Improved answer evaluation.
- Cloud deployment and persistent storage.

## 👨‍💻 Author

**Poorneswar Yalavarthi**

GitHub: https://github.com/poorneswar999

Project Repository: https://github.com/poorneswar999/Maintenance-RAG-Assistant

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.
