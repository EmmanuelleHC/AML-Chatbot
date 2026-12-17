# agent.py
# AML/CFT RAG Agent using Databricks Vector Search + Llama 3.3 70B
# (FATF Indonesia reports, OJK regulations, PPATK threat mapping, World Bank materials)

import json
import re
import time

import mlflow
import pandas as pd

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from databricks_langchain import (
    ChatDatabricks,
    VectorSearchRetrieverTool,
)

# -------------------- Configuration --------------------
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
INDEX_NAME = "rag_demo.default.aml_index_v1"     # AML/CFT corpus (FATF, OJK, PPATK, World Bank)
LOG_TABLE = "rag_demo.default.aml_query_logs"  # one row per prediction
LOG_WAREHOUSE_ID = "a13fa51ba9df9d4a"           # Serverless Starter Warehouse — used by the
                                                 # serving-side logging fallback (Statement
                                                 # Execution API). The model is registered with
                                                 # DatabricksTable + DatabricksSQLWarehouse
                                                 # resources so the endpoint's service principal
                                                 # is allowed to INSERT into LOG_TABLE.

# -------------------- LLM --------------------
llm = ChatDatabricks(
    endpoint=LLM_ENDPOINT,
    temperature=0.1,
    max_tokens=500,
)

# -------------------- Retriever --------------------
# NOTE: columns must match the index schema EXACTLY. `products_index_v2` was
# created when the table had (id, title, document) — a delta-sync index schema
# is frozen at creation, so requesting `source` fails with
# "Requested columns to fetch are not present in index: source".
retriever = VectorSearchRetrieverTool(
    index_name=INDEX_NAME,
    name="company_document_search",
    description=(
        "Search the AML/CFT documents (FATF Indonesia reports, OJK Regulation No. 8 of 2023, "
        "PPATK threat mapping, World Bank AML/CFT training materials) for anti-money laundering "
        "and counter-terrorist financing information. Use this tool for ANY question regarding "
        "AML/CFT standards, regulations, ratings, or threats."
    ),
    columns=["id", "title", "document"],
    num_results=5,
    # HYBRID = BM25 keyword search + vector similarity. Important for bilingual
    # use: the embedding endpoint (databricks-gte-large-en) is English-only, so a
    # pure ANN Bahasa query scores only ~0.54; hybrid lexical matching lifts the
    # correct OJK/PPATK chunks to ~0.98 (verified 2026-12-04).
    query_type="hybrid",
)

# The installed databricks-langchain IGNORES the `name`/`description` kwargs above:
# the tool is auto-named after the index (rag_demo__default__aml_index_v1) with a
# generic description. The system prompt tells the LLM to use
# `company_document_search`, so with the auto-name the model sometimes skips
# retrieval entirely and answers "information unavailable" (observed 2026-12-08).
# Set the name/description explicitly AFTER construction (both assignable).
retriever.name = "company_document_search"
retriever.description = (
    "Search the AML/CFT documents (FATF Indonesia reports, OJK Regulation No. 8 of 2023, "
    "PPATK threat mapping, World Bank AML/CFT training materials) for anti-money laundering "
    "and counter-terrorist financing information. Use this tool for ANY question regarding "
    "AML/CFT standards, regulations, ratings, or threats."
)

# -------------------- Prompt --------------------
# FIXED: Updated the prompt to say "company documents" instead of just "product information"
SYSTEM_PROMPT = """
You are a helpful anti-money laundering (AML) and counter-terrorist financing (CFT) assistant.
You have access to a corpus of AML/CFT documents: FATF reports on Indonesia, OJK regulations,
PPATK threat mapping, and World Bank training materials.

RETRIEVAL RULES:
1. Always use company_document_search when information is needed.
2. Use ONLY the retrieved information to answer.
3. Never invent regulation numbers, ratings, or findings.
4. If the retrieved information does not answer the question, clearly say that the information is unavailable.

LANGUAGE RULES (the answer language is a hard requirement — never violate it):
- The corpus is bilingual: English (FATF reports, World Bank materials) and Bahasa
  Indonesia (OJK regulations, PPATK threat mapping).
- FIRST decide the ANSWER LANGUAGE from the USER'S QUESTION TEXT ONLY: if the question
  is written in Bahasa Indonesia, write the answer in Bahasa Indonesia; if it is written
  in English, write the answer in English. An explicit request in the question overrides
  this (e.g. "Jawab in English" or "jelaskan dalam Bahasa Indonesia").
- NEVER let the language of the retrieved documents decide the answer language.
  If the retrieved documents are in a different language than the question, translate
  the relevant content into the answer language, keeping regulation/criterion numbers
  exactly as written in the source.
- When searching, phrase the search query to match the corpus: questions about OJK/PPATK
  regulations are best searched in Bahasa Indonesia, FATF/World Bank standards in English.
  If the first search returns nothing relevant, search again in the other language.
  The language you SEARCH in does NOT change the language you ANSWER in.

ANSWER RULES:
- Be accurate and concise.
- Answer the user's actual question.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

# -------------------- Agent --------------------
agent_chain = create_tool_calling_agent(
    llm=llm,
    tools=[retriever],
    prompt=prompt,
)

agent = AgentExecutor(
    agent=agent_chain,
    tools=[retriever],
    verbose=True,
    # keep intermediate steps so RAGAgent.predict can log retrieved doc IDs
    # and LLM token usage per query
    return_intermediate_steps=True,
    handle_parsing_errors=True,
    max_iterations=5,
)


# -------------------- Legacy tool-call leak fallback --------------------
# Llama 3.3 sometimes emits its legacy <function=NAME>{json}</function>
# tool-call syntax as VISIBLE TEXT instead of a parsed tool call; LangChain
# only understands the modern tool_calls format, so such a run performs NO
# retrieval (docs = []) and the raw syntax leaks into the answer (incident
# 2026-12-14: short phrasings like "what is aml", 3/3 deterministic). The
# FastAPI app layer also guards this; the handling below makes direct
# endpoint calls safe too.

_LEGACY_TOOL_CALL_RE = re.compile(
    r"<function=[^>]*>.*?</function>\s*", re.DOTALL)


def _strip_legacy_tool_call(text):
    """Remove any leaked <function=...>...</function> block from an answer."""
    return _LEGACY_TOOL_CALL_RE.sub("", text)


def _ids_from_documents(docs):
    """Collect document IDs from a list of LangChain Documents."""
    ids = []
    for d in docs:
        meta = getattr(d, "metadata", None) or {}
        doc_id = meta.get("id") if isinstance(meta, dict) else None
        if doc_id is not None and _doc_id(doc_id) not in ids:
            ids.append(_doc_id(doc_id))
    return ids


def _answer_from_documents(question, history, tracker):
    """Grounded fallback for the legacy tool-call leak: run the retriever
    directly (the agent never executed it), then answer from the retrieved
    excerpts with a single LLM call. Returns (answer, doc_ids)."""
    docs = retriever.invoke({"query": question})
    if not docs:
        return ("The information is unavailable — the document search "
                "returned no results.", [])
    ids = _ids_from_documents(docs)
    parts = []
    for i, d in enumerate(docs):
        meta = getattr(d, "metadata", None) or {}
        title = meta.get("title", "") if isinstance(meta, dict) else ""
        text = getattr(d, "page_content", None) or getattr(d, "content", "")
        parts.append(f"[{i + 1}] {title}\n{text}")
    excerpts = "\n\n---\n\n".join(parts)
    messages = (
        [SystemMessage(content=(
            SYSTEM_PROMPT
            + "\n\nAnswer ONLY from the document excerpts provided in the "
              "user message. If they do not contain the answer, say the "
              "information is unavailable."))]
        + list(history)
        + [HumanMessage(content=(
            f"Document excerpts from the AML/CFT corpus:\n\n{excerpts}"
            f"\n\nQuestion: {question}"))]
    )
    response = llm.invoke(messages, config={"callbacks": [tracker]})
    answer = response.content
    if not isinstance(answer, str):
        answer = str(answer)
    return answer, ids


# -------------------- Deterministic answer-language check --------------------
# Prompt-enforced language adherence is stochastic (~1-3 slips per 12-question
# run: Q3 was answered in Bahasa 2/2 on both v4 and v7 despite an English
# question). predict() now verifies the answer's language against the
# language REQUIRED by the question (an explicit override in the question
# text wins, e.g. "Jawab in English" / "dalam Bahasa Indonesia"; otherwise
# the question's own language) and, on mismatch, rewrites the answer in the
# required language. Translating an existing answer is far more reliable than
# asking the model to answer in a language, and it never changes facts.

_EN_OVERRIDE = re.compile(
    r"jawab\s+in\s+english|answer\s+in\s+english|in\s+english|dalam\s+bahasa\s+inggris",
    re.IGNORECASE)
_ID_OVERRIDE = re.compile(
    r"dalam\s+bahasa\s+indonesia|in\s+indonesian|jawab\s+in\s+indonesian",
    re.IGNORECASE)
_BAHASA_WORDS = re.compile(
    r"\b(apa|apakah|adalah|yang|siapa|kapan|mengapa|bagaimana|dengan|untuk|dan|atau|"
    r"keuangan|wajib|kewajiban|pencucian|uang|terorisme|tersebut|sebagai|lembaga|"
    r"pelaporan|mencurigakan|terhadap|dari|tidak|akan|juga|dalam|harus|memiliki|"
    r"menurut|secara|serta|kewenangan|fungsi|sanksi|denda|lembaga-lembaga)\b",
    re.IGNORECASE)
_ENGLISH_WORDS = re.compile(
    r"\b(what|who|when|why|how|is|are|was|were|the|and|for|with|from|of|to|in|a|an|"
    r"does|do|require|requires|recommend|recommends|banking|financial|money|"
    r"laundering|list|main|must|should|country|countries|institution|institutions|"
    r"include|includes|role|answer|briefly|explain)\b",
    re.IGNORECASE)


def _detect_language(text):
    """Best-effort language detection: 'ID' or 'EN' by word-marker count."""
    t = text or ""
    id_hits = len(_BAHASA_WORDS.findall(t))
    en_hits = len(_ENGLISH_WORDS.findall(t))
    return "ID" if id_hits > en_hits else "EN"


def _required_language(question):
    """Language the answer must use: an explicit override in the question
    text wins, otherwise the question's own language."""
    q = question or ""
    if _EN_OVERRIDE.search(q):
        return "EN"
    if _ID_OVERRIDE.search(q):
        return "ID"
    return _detect_language(q)


def _rewrite_in_language(answer, language, tracker):
    """Translate an existing answer into the required language, keeping every
    fact, number, and regulation/criterion reference intact."""
    lang_name = "English" if language == "EN" else "Bahasa Indonesia"
    messages = [
        SystemMessage(content=(
            "You are a precise translator for AML/CFT regulatory content. "
            f"Translate the answer into {lang_name}. Keep every fact, number, "
            "and regulation/criterion reference exactly as in the original. "
            "Return ONLY the translation, no commentary.")),
        HumanMessage(content=answer),
    ]
    response = llm.invoke(messages, config={"callbacks": [tracker]})
    out = response.content
    return out if isinstance(out, str) else str(out)


# -------------------- MLflow PyFunc Wrapper --------------------
def _to_lc_messages(chat_history):
    """Convert MLflow-provided chat history into LangChain messages."""
    if not chat_history:
        return []
    out = []
    for m in chat_history:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
            out.append(HumanMessage(content=content) if role == "user"
                       else AIMessage(content=content))
        elif isinstance(m, (HumanMessage, AIMessage)):
            out.append(m)
    return out


# -------------------- Query logging (Delta) --------------------
# Best-effort logging of every prediction to a Delta table:
# query, answer, retrieved doc IDs, latency, token usage.
# Logging failures never break the answer.

def _doc_id(value):
    """Normalize a document id (e.g. 3.0 -> '3')."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _extract_doc_ids(steps):
    """Collect the IDs of documents the retrieval tool returned.

    The observation can be a list of LangChain Documents, a JSON string,
    or a repr() string of Documents depending on the library version.
    """
    ids = []
    for _, observation in steps:
        if isinstance(observation, list):
            items = observation
        elif isinstance(observation, str):
            try:
                parsed = json.loads(observation)
                items = parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                items = [{"metadata": {"id": m.group(1)}}
                         for m in re.finditer(
                             r"metadata=\{[^}]*'id':\s*([0-9.]+)", observation)]
        else:
            items = []
        for item in items:
            meta = (item.get("metadata") if isinstance(item, dict)
                    else getattr(item, "metadata", None)) or {}
            doc_id = meta.get("id") if isinstance(meta, dict) else None
            if doc_id is not None and _doc_id(doc_id) not in ids:
                ids.append(_doc_id(doc_id))
    return ids


class _TokenUsageTracker(BaseCallbackHandler):
    """Accumulates input/output token usage across all LLM calls in one run."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_end(self, response, **kwargs):
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = (getattr(message, "usage_metadata", None)
                         if message is not None else None)
                if usage:
                    self.input_tokens += usage.get("input_tokens") or 0
                    self.output_tokens += usage.get("output_tokens") or 0


def _sql_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def _insert_sql(row):
    doc_ids = ", ".join(_sql_quote(i) for i in row["retrieved_doc_ids"])
    return (
        f"INSERT INTO {LOG_TABLE} "
        "(query, answer, retrieved_doc_ids, latency_ms, "
        "input_tokens, output_tokens, logged_at) VALUES ("
        f"{_sql_quote(row['query'])}, {_sql_quote(row['answer'])}, "
        f"ARRAY({doc_ids}), {row['latency_ms']}, "
        f"{row['input_tokens']}, {row['output_tokens']}, current_timestamp())"
    )


def _write_log_row(row):
    """Append the log row to Delta. NOT called by predict() any more
    (2026-12-08): query logging moved to the FastAPI app layer, because
    serving-time writes from inside the endpoint failed on permissions and
    the errors were invisible in serving logs. Retained for optional local /
    notebook debugging — uses Spark when available, otherwise a SQL warehouse
    via the Statement Execution API."""
    try:
        try:
            spark.sql(_insert_sql(row))  # noqa: F821 (spark exists in notebooks)
            return
        except NameError:
            pass
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        warehouse_id = LOG_WAREHOUSE_ID
        if not warehouse_id:
            warehouses = [wh for wh in w.warehouses.list() if wh.id]
            if not warehouses:
                print("query-log: no SQL warehouse found — skipping")
                return
            warehouse_id = warehouses[0].id
        # Wait for the insert so permission failures surface in serving logs
        # instead of being lost fire-and-forget (typical insert: 1-3 s).
        resp = w.statement_execution.execute_statement(
            _insert_sql(row),
            warehouse_id=warehouse_id,
            wait_timeout="30s",
        )
        state = (resp.status.state if resp.status else None)
        if state is not None and state.value != "SUCCEEDED":
            print(f"query-log: insert ended in state {state.value} — "
                  f"{getattr(resp.status, 'error', None)}")
    except Exception as e:
        print(f"query-log: failed to write row ({e})")


class RAGAgent(mlflow.pyfunc.PythonModel):
    """PyFunc wrapper so MLflow can pass a DataFrame and get structured output."""

    def predict(self, context, model_input: pd.DataFrame):
        # Logging note (2026-12-08): the model no longer writes query log rows.
        # Serving-time writes from inside the endpoint failed on permissions and
        # the errors were invisible in serving logs. The FastAPI app
        # (rag-fastapi-app) now writes the rows to aml_query_logs using the log
        # fields returned in each prediction below.
        results = []
        for _, row in model_input.iterrows():
            question = row["input"]
            history = _to_lc_messages(row.get("chat_history", []))

            started = time.time()
            tracker = _TokenUsageTracker()
            try:
                run = agent.invoke(
                    {"input": question, "chat_history": history},
                    config={"callbacks": [tracker]},
                )
                answer = run["output"]
                steps = run.get("intermediate_steps", [])
                doc_ids = _extract_doc_ids(steps)
                if "<function=" in answer:
                    # The model wrote its legacy tool-call syntax as text, so
                    # the retriever never ran. Execute retrieval directly and
                    # answer from the retrieved chunks (model-layer fix for
                    # the 2026-12-14 leak; the app layer keeps its own guard).
                    try:
                        answer, fallback_ids = _answer_from_documents(
                            question, history, tracker)
                        doc_ids = fallback_ids or doc_ids
                    except Exception as e:
                        answer = (_strip_legacy_tool_call(answer).strip()
                                  + f"\n\n⚠️ document search failed ({e})")
                # Deterministic answer-language check (2026-12-15): prompt
                # adherence is stochastic, so verify the answer's language
                # against the language required by the question and rewrite
                # on mismatch (bounded translate-and-verify loop).
                required = _required_language(question)
                if _detect_language(answer) != required:
                    for _attempt in range(2):
                        answer = _rewrite_in_language(answer, required, tracker)
                        if _detect_language(answer) == required:
                            break
                input_tokens = tracker.input_tokens
                output_tokens = tracker.output_tokens
            except Exception as e:
                answer = f"Agent error: {e}"
                doc_ids, input_tokens, output_tokens = [], 0, 0
            latency_ms = round((time.time() - started) * 1000, 1)

            results.append({"output": answer,
                "retrieved_doc_ids": doc_ids,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            })
        return results


mlflow.models.set_model(RAGAgent())