# 🛠️ Maintenance Document-Based AI Assistant Using RAG

An AI-powered maintenance assistant that uses **Retrieval-Augmented Generation (RAG)** to answer maintenance-related questions using information retrieved from PDF and TXT documents.

The application extracts document content, generates embeddings, stores them in ChromaDB, retrieves relevant information and generates context-based answers using a Groq-hosted Large Language Model.

---

## 📌 Project Overview

Maintenance engineers often need to search through multiple technical documents to find information about equipment problems, troubleshooting procedures and preventive maintenance.

This project provides an AI-powered solution that makes maintenance information easier to access.

Instead of directly asking an AI model to answer questions using its general knowledge, this system first retrieves relevant information from the uploaded maintenance documents and then generates an answer based on the retrieved content.

If the required information is not available in the documents, the assistant provides a fallback response rather than generating unsupported information.

## 🎯 Objectives

- Develop a document-based AI maintenance assistant.
- Support PDF and TXT maintenance documents.
- Implement document loading and text chunking.
- Generate embeddings using HuggingFace.
- Store embeddings in ChromaDB.
- Retrieve relevant information using semantic similarity search.
- Generate context-based answers using a Groq LLM.
- Display relevant source documents and retrieved passages.
- Reduce unsupported or irrelevant AI responses.

## ✨ Key Features

- **Document Upload:** Upload maintenance-related PDF and TXT documents.
- **Document Processing:** Extract text and split documents into smaller chunks.
- **Embedding Generation:** Convert text chunks into numerical vector representations.
- **Vector Database:** Store document embeddings using ChromaDB.
- **Semantic Search:** Find relevant document chunks based on question meaning.
- **AI Answer Generation:** Generate answers using Groq LLM.
- **Source References:** Display the documents and passages used to generate answers.
- **Fallback Handling:** Handle questions when relevant information is unavailable.
- **Document Management:** Manage and rebuild the document index.
- **Question History:** Maintain question and answer records.
- **Dashboard:** Display document and retrieval statistics.

---

## 🏗️ System Architecture

The project follows a Retrieval-Augmented Generation (RAG) architecture with two main workflows:

1. Document ingestion and indexing.
2. User query processing and answer generation.

### RAG Architecture Diagram

```text
          MAINTENANCE DOCUMENTS
                 PDF / TXT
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
                    | (Stored document chunks
                    |  and embeddings)
                    |
USER QUESTION       |
      |             |
      v             |
Question Embedding  |
      |             |
      v             |
  Similarity Search |
      |             |
      v             |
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
  Final AI Answer
      |
      v
 Answer + Source Documents
```

### Workflow Explanation

**1. Document Loading**

The system accepts PDF and TXT files and extracts their text using document loaders.

**2. Text Chunking**

Large documents are divided into smaller text chunks using RecursiveCharacterTextSplitter.

Default configuration:
- Chunk Size: 500
- Chunk Overlap: 50

**3. Embedding Generation**

The HuggingFace `sentence-transformers/all-MiniLM-L6-v2` model converts document chunks into numerical vectors.

**4. Vector Storage**

ChromaDB stores the generated embeddings along with their document content and metadata.

**5. Question Embedding**

When a user submits a question, the same embedding model converts the question into a vector representation.

**6. Similarity Search**

The question embedding is compared against stored document embeddings to find relevant information.

**7. Retrieve Relevant Chunks**

The system retrieves up to four relevant document chunks by default.

**8. Similarity Threshold Check**

The retrieved results are checked against a configured similarity threshold. If relevant information is unavailable, the system returns a fallback response.

**9. Answer Generation**

The retrieved document context is passed to the Groq LLM with instructions to answer only using the provided information.

**10. Final Answer**

The application displays the generated answer along with source documents and relevant retrieved passages.

---

## 🧰 Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface and dashboard |
| LangChain | Document processing and RAG integration |
| HuggingFace | Embedding generation |
| all-MiniLM-L6-v2 | Text embedding model |
| ChromaDB | Vector database |
| Groq API | LLM inference |
| openai/gpt-oss-120b | Language model |
| PyPDF | PDF text extraction |
| Pytest | Unit testing |

---

## 📂 Project Structure

```text
maintenance-rag-assistant/
│
├── main.py                 # Streamlit application
├── config.py               # Application configuration
├── document_loader.py      # PDF and TXT document loading
├── chunking.py             # Text chunking
├── embeddings.py           # HuggingFace embeddings
├── vector_store.py         # ChromaDB operations
├── retriever.py            # Semantic search and retrieval
├── llm_handler.py          # Groq LLM integration
├── logger.py               # Application logging
│
├── documents/              # Sample maintenance documents
│   ├── conveyor_maintenance.txt
│   ├── electrical_safety.txt
│   ├── motor_maintenance.txt
│   ├── preventive_maintenance.txt
│   └── sensor_troubleshooting.txt
│
├── vector_db/              # Vector database storage
├── logs/                   # Application logs
├── sample_outputs/         # Sample output data
├── tests/                  # Unit test cases
│
├── .streamlit/             # Streamlit configuration
├── .env.example            # Environment variable template
├── .gitignore
├── requirements.txt        # Project dependencies
└── README.md
```

---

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

### Step 2: Navigate to the Project Folder

```bash
cd Maintenance-RAG-Assistant
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure Environment Variables

Create a `.env` file in the project root directory.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from:

https://console.groq.com/keys

**Security Note:** Never upload your `.env` file or expose your API key on GitHub.

### Step 7: Run the Application

```bash
streamlit run main.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The first execution may take additional time because the HuggingFace embedding model needs to be downloaded.

---

## 🖥️ How to Use the Application

### 1. Ask Assistant

Enter a maintenance-related question and receive an answer based on the indexed maintenance documents.

### 2. Documents

- Upload PDF or TXT documents.
- Process uploaded documents.
- Index sample maintenance documents.
- View extracted document content.
- Manage indexed documents.
- Rebuild the document index when required.

### 3. Dashboard

View information such as:

- Total indexed documents.
- Total stored chunks.
- Number of questions asked.
- Unanswered questions.

### 4. History

Review previously submitted questions and generated answers.

### 5. Retrieval Settings

Configure retrieval-related parameters such as:

- Chunk size.
- Chunk overlap.
- Number of retrieved chunks.
- Similarity threshold.

---

## 💡 Example Questions

### Supported Questions

1. Why does a conveyor belt vibrate?
2. What are the common causes of motor overheating?
3. What should be checked when a temperature sensor gives incorrect readings?
4. What is preventive maintenance?
5. What are the electrical safety precautions?

### Unsupported Questions

1. Who invented the telephone?
2. What is today's weather?
3. What is the exact operating temperature of a particular motor model if it is not documented?
4. What is the manufacturer's recommended lubrication interval if it is not documented?

For questions where relevant information cannot be retrieved, the assistant returns:

```text
I don't know based on the provided maintenance documents.
```

---

## 🧪 Testing

The project includes automated tests using Pytest.

Run the test suite:

```bash
pytest -q
```

The tests cover:

- Document loading.
- Text chunking.
- LLM handling.
- Information retrieval.
- Application functionality.

The test suite uses test fixtures and mock components where appropriate, so external API calls are not required for every test.

---

## 🔐 Security and Reliability

- API keys are stored in environment variables.
- Uploaded files are validated.
- Duplicate document content is detected.
- Retrieved document content is used as reference information.
- The LLM is instructed to answer using retrieved context.
- Unsupported questions receive a fallback response.
- Application errors and retrieval activities are logged.

---

## ⚠️ Limitations

- Scanned PDFs requiring OCR are not supported unless OCR functionality is added.
- Complex PDF tables and diagrams may not be extracted correctly.
- Answer quality depends on the uploaded documents and retrieval relevance.
- Internet access is required for Groq API requests and initial embedding model downloads.
- The application is intended as a demonstration project, not a production-critical industrial maintenance system.
- Uploaded documents and generated vector data may require persistent storage configuration for cloud deployment.

---

## 🚀 Future Enhancements

- OCR support for scanned PDF documents.
- Hybrid search combining keyword and vector search.
- Improved retrieval using reranking techniques.
- Conversational memory.
- User authentication and access management.
- Better answer evaluation and retrieval metrics.
- Cloud deployment with persistent storage.

---

## 👨‍💻 Author

**Poorneswar Yalavarthi**

GitHub: https://github.com/poorneswar999

Project Repository:

https://github.com/poorneswar999/Maintenance-RAG-Assistant

---

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.
