# Design Decisions – Maintenance RAG Assistant

## 1. Assumptions Made

- Maintenance knowledge is provided through PDF and TXT documents.
- The initial knowledge base contains a small collection of sample maintenance documents.
- Users ask questions in English.
- The assistant should answer only using information retrieved from the available documents.
- If relevant information is unavailable, the assistant should return: "I don't know based on the provided maintenance documents."
- The application is designed for educational and demonstration purposes, not real industrial maintenance decisions.

## 2. Trade-offs Considered

- **Local Embeddings vs API Embeddings:** Selected HuggingFace `all-MiniLM-L6-v2` to generate embeddings locally, reducing API costs and external dependencies.
- **ChromaDB vs Cloud Vector Database:** Selected ChromaDB because it is lightweight, easy to configure, and supports persistent local storage.
- **Chunk Size:** Selected 500 characters with 50-character overlap to balance retrieval relevance and context preservation.
- **Retrieval Strategy:** Selected top-4 similarity search with a minimum similarity threshold of 0.20. These are initial settings and may require tuning.
- **Groq API vs Local LLM:** Selected Groq for convenient LLM integration without requiring a powerful local GPU.
- **Streamlit vs React:** Selected Streamlit to simplify development and focus on the core RAG workflow.

## 3. Improvements for Production

If this application were deployed in a real industrial environment, I would make the following improvements:

1. **Advanced Retrieval:** Implement hybrid search combining keyword search and vector similarity, followed by reranking for better accuracy.
2. **Better Document Processing:** Add OCR support for scanned PDFs and improve extraction of tables, diagrams, and technical specifications.
3. **Security:** Implement user authentication, role-based access control, secure document storage, and API key management.
4. **Evaluation:** Build an evaluation dataset to measure retrieval accuracy, answer relevance, and unsupported-answer handling.
5. **Scalability:** Consider a managed vector database and cloud deployment to support multiple users and larger document collections.
6. **Monitoring:** Add performance monitoring, error tracking, usage analytics, and improved audit logs.
7. **Data Protection:** Implement document access permissions, encryption, log retention policies, and secure handling of sensitive maintenance information.

## Conclusion

The project demonstrates the complete Retrieval-Augmented Generation workflow, including document loading, chunking, embedding generation, vector storage, similarity-based retrieval, LLM response generation, and retrieval logging.

The current implementation provides a functional foundation that can be extended into a secure, scalable, and reliable industrial maintenance knowledge assistant.