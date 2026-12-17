Here’s a more natural, human-sounding version of your project description. I’ve kept the technical details and results while making each topic clearer and more concise.

# **AML/CFT Bilingual RAG Chatbot**

### **Tech Stack**

- **Platform:** Databricks, Model Serving, and FastAPI.
- **Retrieval:** Databricks Vector Search with Hybrid Search (BM25 + Vector Search).
- **Embedding Model:** `databricks-gte-large-en`.
- **LLM:** `databricks-meta-llama-3-3-70b-instruct`.
- **Evaluation:** MLflow GenAI, RetrievalGroundedness, RelevanceToQuery, and custom evaluation guidelines.
- **Deployment & Data:** Databricks Asset Bundles, Delta Tables, and Serverless SQL Warehouse.

### **Latest Evaluation Results (16 December 2026)**

- **Retrieval Performance:** Hybrid Search achieved 13/13 successful retrievals at Hit\@5, compared to 12/13 with ANN.
- **Answer Quality:** All 13 questions received grounded answers in the correct language on the first attempt.
- **Reliability:** No answer leaks or agent execution errors were observed.
- **Latency:** Response times ranged from 2.2 to 9.7 seconds, with a median of 4.2 seconds (model-reported).
- **Benchmark Coverage:** Tested against 13 bilingual and mixed-language questions covering AML/CFT regulations, FATF recommendations, and Indonesia's regulatory framework.

**Evaluation Note:** Q13, which covers FATF Recommendation 5, passed the benchmark criteria but still has a claim-level attribution issue because the corpus does not contain the full normative recommendation text.

### **Design Decisions**

- **Hybrid Search:** Combines keyword matching and semantic search to improve retrieval accuracy, especially for Bahasa Indonesia queries and specific regulatory references.
- **English-Only Embeddings:** Uses Databricks GTE Large EN as a managed embedding service, while Hybrid Search helps compensate for its limitations with Bahasa Indonesia.
- **Separate Ingestion and Serving:** Handles PDF parsing, chunking, embedding, and indexing through batch workflows to keep the chatbot's serving endpoint lightweight.
- **Databricks Asset Bundles:** Uses Asset Bundles to manage notebooks, application code, and job configurations in a consistent and reproducible deployment process.
- **Scale-to-Zero Serving:** Reduces infrastructure costs by allowing serving resources to scale down when there are no incoming requests.
- **Language Consistency:** Uses language detection after generation and a translate-and-verify process to ensure responses match the language of the user's question.
- **Query Logging:** Uses FastAPI background tasks and the Statement Execution API to record retrieved document IDs, response latency, and token usage without delaying the main response.

### **Key Implementations**

- Built a bilingual RAG chatbot that retrieves relevant regulatory documents and generates grounded answers.
- Implemented document tracking to identify which sources support each response.
- Added automated language detection and verification to maintain language consistency.
- Integrated query logging to monitor response latency, token usage, and retrieval results.
- Developed a repeatable 13-question benchmark to evaluate retrieval and answer quality.
- Implemented error handling and troubleshooting for more reliable deployment and operation.