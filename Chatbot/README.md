# AML/CFT Bilingual RAG Chatbot

## 1. Project Overview

The **AML/CFT Bilingual RAG Chatbot** is a Databricks-native assistant for anti-money-laundering (AML) and counter-terrorist-financing (CFT) questions. It serves a browser chat interface and a REST API, supports English and Bahasa Indonesia.

The application is aimed at compliance officers, reporting entities (`Pihak Pelapor`), employees, auditors, and general users. It provides practical regulatory explanations, not formal legal advice.

## 2. Problem Statement

AML/CFT obligations are distributed across long bilingual documents, international standards, Indonesian regulations, and threat typologies. A general-purpose LLM alone can hallucinate requirements, miss jurisdiction-specific rules, or answer in the wrong language. This project separates **grounded retrieval** from **generation**, then adds language controls, operational safeguards, query logging, and a repeatable evaluation benchmark.

Specific goals:

- Retrieve the most relevant source passages for each question.
- Answer only from retrieved content and avoid invented regulation numbers or findings.
- Match the answer language to the user's language, independently of the source language.
- Preserve useful follow-up context while isolating conversations by user role.
- Measure retrieval, grounding, language consistency, reliability, and latency.

## 3. Key Features

- **Bilingual question answering:** English and Bahasa Indonesia, including mixed-language benchmark questions.
- **Hybrid retrieval:** combines BM25 keyword matching with vector similarity to support regulatory references and Indonesian-language queries.
- **Source-grounded generation:** prompts the LLM to search the corpus, use retrieved passages, and admit when information is unavailable.
- **Role-based conversations:** five professional roles have separate client-side conversations; role switching does not mix histories.
- **Conversational context:** sends up to ten prior messages from the active role so follow-up questions retain relevant context.
- **Persistent chat history:** conversations survive page reloads through browser `localStorage`.
- **API access:** an authenticated `/chat` endpoint complements the browser-oriented `/ask` interface.
- **Operational telemetry:** background tasks record questions, answers, retrieved document IDs, latency, and token usage in `rag_demo.default.aml_query_logs` without delaying responses.
- **Reliability safeguards:** legacy Llama tool-call output is detected, retrieval is retried, and remaining raw tool-call text is stripped with a warning.
- **Cost-aware serving:** scale-to-zero serving reduces infrastructure cost during idle periods.

## 4. Technology Stack

| Layer | Component |
| --- | --- |
| User experience | FastAPI, HTML/CSS/JavaScript chat UI, Uvicorn |
| Application | Databricks Apps, Databricks SDK, Pydantic |
| Reasoning | LangChain tool-calling agent, Databricks Model Serving |
| Language model | `databricks-meta-llama-3-3-70b-instruct` (temperature `0.1`) |
| Embeddings | Databricks-managed `databricks-gte-large-en` |
| Retrieval | Databricks Vector Search, hybrid BM25 + approximate nearest-neighbor search |
| Storage | Delta tables for document chunks and query logs; serverless SQL Warehouse |
| Evaluation | MLflow GenAI, RetrievalGroundedness, RelevanceToQuery, custom guidelines |
| Deployment | Declarative Automation Bundle (`rag_current_bundle`), FastAPI app resources |

## 5. System Architecture

1. **User question** is submitted through the browser role view or the authenticated API.
2. **FastAPI** (`rag-fastapi-app/app.py`) validates input, serializes the active role's history, and calls the deployed `rag-agent-endpoint`.
3. **The serving agent** invokes its vector-search tool and retrieves up to five passages from `rag_demo.default.aml_index_v1`.
4. **Hybrid search** ranks keyword matches and semantic matches together. Relevant citations are tracked for evaluation and logging.
5. **Llama 3.3 70B** generates a concise answer from the retrieved passages. The system prompt enforces source use and user-question language.
6. **FastAPI** returns the answer immediately, then schedules asynchronous logging to the Delta table. Model-reported latency is preferred over app-side latency.
7. **Browser state** persists each role's conversation locally and renders the response; the API returns the same answer to programmatic clients.

Ingestion and serving are deliberately separate: document parsing, corpus-specific splitting, embedding, and indexing run as batch preparation, leaving the endpoint focused on retrieval and generation.

## 6. Technical Implementation

- **Document preparation:** `split_corpus.py` selects content-aware splitters for FATF recommendations/criteria, numbered regulations, Markdown headings, and paragraphs. Chunks below 200 characters are discarded; oversized chunks are flagged.
- **Managed index:** prepared chunks are embedded and indexed with `id`, `title`, and `document` columns. The current index is `aml_index_v1`.
- **Retrieval tool:** five results are requested with `query_type="hybrid"`. The agent explicitly searches when information is needed and performs up to five iterations.
- **Language control:** answer language is determined from the question alone. Explicit language requests override the default, retrieved-source language never changes the answer language, and regulation numbers remain unchanged during translation.
- **Legacy tool-call handling:** if visible `<function=...>` output appears, the app retries with a retrieval-forcing prefix; direct endpoint calls also include a grounded fallback. If cleanup is required, the response warns that it may be incomplete.
- **Authentication:** browser requests rely on Databricks app sign-in. `POST /chat` requires the `X-API-Key` header, whose value is supplied from a Databricks secret rather than checked into source.
- **Observability:** logging uses FastAPI background tasks and the Statement Execution API. Failures are logged by the app without changing the user-visible answer.
- **Reproducibility:** the Declarative Automation Bundle manages notebook and job resources, with `dev` and `prod` targets for consistent deployment.

## 7. Evaluation & Results

The December 16, 2026 benchmark used **13 bilingual and mixed-language questions** covering AML/CFT regulations, FATF recommendations, and Indonesia's regulatory framework.

| Dimension | Result |
| --- | --- |
| Retrieval Hit@5 — Hybrid Search | **13/13 successful retrievals** |
| Retrieval Hit@5 — ANN only | **12/13** |
| Grounded answers in the requested/correct language | **13/13 on the first attempt** |
| Answer leaks or agent execution errors | **None observed** |
| Model-reported response latency | **2.2–9.7 seconds; median 4.2 seconds** |

**Known evaluation caveat:** Q13, concerning FATF Recommendation 5, met the benchmark criteria but retained a claim-level attribution issue because the corpus does not include the full normative recommendation text. This is a useful reminder that benchmark success does not replace complete source coverage.

## 8. API Documentation

### `GET /ask` — browser chat

Returns `{"answer": "..."}`. Intended for the signed-in browser UI, so the `role` parameter is informational and history is supplied by the client.

| Parameter | Required | Description |
| --- | --- | --- |
| `q` | Yes | User question |
| `role` | No | Client conversation role; defaults to `General User` |
| `chat_history` | No | JSON array of `{"role":"user"|"assistant","content":"..."}` turns |

### `POST /chat` — programmatic access

Requires `X-API-Key: <configured-key>`. Send a JSON body containing `question` and optional `chat_history`:

```json
{
  "question": "What are the customer due diligence obligations under OJK Regulation No. 8 of 2023?",
  "chat_history": []
}
```

A successful response is `{"answer": "..."}`. Invalid or missing API keys return **401**; upstream agent failures return **502**. The `/ask` route returns a user-readable error message in `answer` for browser debugging.


## 9. Limitations & Future Improvements

### Current limitations

- **Source coverage is finite:** the corpus does not contain every FATF normative recommendation or every later regulatory update; Q13 demonstrates an attribution gap despite passing overall evaluation.
- **English-oriented embeddings:** `databricks-gte-large-en` is English-oriented. Hybrid search mitigates Indonesian retrieval weakness, but a multilingual embedding model could improve semantic coverage.
- **No automatic corpus refresh:** current ingestion is a batch/prepared corpus rather than a continuously monitored feed of official publications.
- **Chat is not professional legal advice:** users remain responsible for verifying official Indonesian rules and regulator guidance.
- **Latency remains multi-second:** the measured median is 4.2 seconds, so interactive streaming and response caching may improve perceived responsiveness.
- **Local history:** conversation persistence uses browser storage rather than an authenticated server-side account history.
- **Limited RBAC:** roles separate conversations but do not themselves enforce entitlement or authorization policy.

### Proposed improvements

1. Add an official-source ingestion pipeline with scheduled updates, document versioning, and freshness checks.
2. Evaluate multilingual or Indonesian-focused embeddings alongside the current hybrid baseline.
3. Show verified source titles/passages in the user interface and strengthen claim-level citation evaluation.
