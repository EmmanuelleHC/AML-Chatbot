# Databricks notebook source
# MAGIC %md
# MAGIC ## What is RAG (Retrieval-Augmented Generation)?
# MAGIC
# MAGIC RAG is a method that improves an LLM by letting it look up external knowledge before answering.
# MAGIC
# MAGIC Instead of relying only on what it was trained on, the model:
# MAGIC
# MAGIC retrieves relevant information and uses it to generate a more accurate response
# MAGIC
# MAGIC RAG = Retrieval (find relevant data) + Generation (use it to answer).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Why RAG is needed
# MAGIC
# MAGIC LLMs on their own can:
# MAGIC
# MAGIC Hallucinate
# MAGIC
# MAGIC Give outdated answers
# MAGIC
# MAGIC Use unreliable information
# MAGIC
# MAGIC Confuse similar terms
# MAGIC
# MAGIC **RAG fixes this by grounding responses in real, trusted data sources.**

# COMMAND ----------

# MAGIC %md
# MAGIC ## How RAG works (high level)
# MAGIC Step 1 — **Prepare external data**
# MAGIC Documents, databases, APIs, etc.
# MAGIC Converted into a searchable format
# MAGIC
# MAGIC Step 2 — **Embed the data**
# MAGIC Text is converted into vectors (numbers) using an embedding model
# MAGIC stored in a vector database
# MAGIC
# MAGIC Step 3 — **User asks a question**
# MAGIC The query is also converted into a vector
# MAGIC
# MAGIC Step 4 — **Retrieve relevant information**
# MAGIC System finds the most similar documents from the vector database
# MAGIC
# MAGIC Step 5 — **Augment the prompt**
# MAGIC Retrieved data is added to the user query
# MAGIC
# MAGIC Step 6 — **Generate answer** 
# MAGIC LLM uses:
# MAGIC its training knowledge + retrieved context.
# MAGIC Produces a grounded, accurate response

# COMMAND ----------

# MAGIC %md
# MAGIC ![](/Workspace/Users/admin@bdouk564.onmicrosoft.com/jumpstart-fm-rag.jpg)

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Convert dataframe to 
# MAGIC    Catalog = Database environment or container.
# MAGIC    Schema = Folder inside the catalog.
# MAGIC    Table = Actual data stored inside the schema.
# MAGIC 2. Data is stored in Unity Catalog (for example, rag_demo.default.products_te), then create a Vector Search endpoint (demo_endpoint), and finally  create a Vector Search index connected to your Unity Catalog table. The index makes  data searchable using embeddings.
# MAGIC 3. Retrieve all available Model Serving endpoints in your workspace and loops through them to print their names.
# MAGIC 4. Connecting your existing Unity Catalog Delta table (source_table) to the Vector Search endpoint (demo_endpoint), using the id column as the unique identifier for each record and the document column as the text input for embedding generation;
# MAGIC 5. Databricks Vector Search client, then uses vsc.list_indexes("demo_endpoint") to retrieve all Vector Search indexes associated with the demo_endpoint endpoint and displays the results in your Databricks notebook, allowing you to verify whether your index (created from your Unity Catalog table) exists and check its details; in simple terms, you're checking what searchable data indexes are available inside your Vector Search endpoint.
# MAGIC 6.packages your RAG agent using MLflow, records its dependencies and required resources (LLM and Vector Search index), and registers it in Unity Catalog so it can be deployed and served.
# MAGIC 7. This code configures MLflow, packages your agent.py RAG application with its LLM and Vector Search dependencies, logs it as an MLflow model, and registers it in Unity Catalog under rag_demo.default.product_rag_agent so it can be versioned and deployed.
# MAGIC 8. This code loads version 1 of your registered RAG agent from Unity Catalog using MLflow, then defines a predict_fn() function that accepts a user's question and chat history, sends them to the model for prediction, extracts the generated answer, and returns it as a string.

# COMMAND ----------

# MAGIC %pip install \
# MAGIC     "databricks-sdk" \
# MAGIC     "databricks-langchain" \
# MAGIC     "databricks-vectorsearch" \
# MAGIC     "langchain==0.3.27" \
# MAGIC     "mlflow[databricks]>=3.4.0"
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Step 0 — CONFIG (catalog/schema from job parameters)
# COMMAND ----------
# ---- CONFIG ----
# catalog / schema are passed as job parameters (see resources/databricks.yml);
# they are read with dbutils.widgets.get(). When running interactively, set the
# "catalog" and "schema" widgets at the top of the notebook (they may already
# exist from a previous run).

CATALOG = dbutils.widgets.get("catalog")
SCHEMA  = dbutils.widgets.get("schema")

# Set the default catalog and schema (same behavior as the bundle's main entry point)
spark.sql(f"USE CATALOG `{CATALOG}`")
spark.sql(f"USE SCHEMA `{SCHEMA}`")

TABLE_NAME            = f"{CATALOG}.{SCHEMA}.aml_documents_te"   # AML PDF chunks
INDEX_NAME            = f"{CATALOG}.{SCHEMA}.aml_index_v1"       # AML/CFT vector index
MODEL_NAME            = f"{CATALOG}.{SCHEMA}.aml_rag_agent"
VS_ENDPOINT           = "demo_endpoint2"
LLM_ENDPOINT          = "databricks-meta-llama-3-3-70b-instruct"
EMBEDDING_ENDPOINT    = "databricks-gte-large-en"
SERVING_ENDPOINT_NAME = "rag-agent-endpoint"

# agent.py lives next to this notebook (src/rag_current_bundle/). Its path is
# resolved dynamically in the "Verify agent.py" cell (Step 6) so the notebook
# works both in the source tree and from the deployed .bundle copy.

print("Table:  ", TABLE_NAME)
print("Index:  ", INDEX_NAME)
print("Model:  ", MODEL_NAME)

# COMMAND ----------

# DBTITLE 1,Step 1 — Build chunked AML table (structure-aware split via split_corpus.py)
# Chunking strategy: structure-aware splitters from split_corpus.py (this
# folder). ai_parse_document is used only to extract text — each PDF's full
# text is then re-split semantically:
#   - FATF reports     → 'Recommendation N' headings ('Criterion N.M' sub-split)
#   - numbered lists   → items 1., 2., 3., ...
#   - markdown headers → ## / ### sections
#   - fallback         → merge paragraphs to ~800 chars
# company_policy.pdf is excluded by path filter (old products demo).
#
# ⚠ NOTE: mode("overwrite") on the source table BREAKS the delta-sync index's
# sync pipeline ("Failed to resolve flow: __online_index_view" — same issue as
# the old products_te). After re-running this cell, DROP the index
# (rag_demo.default.aml_index_v1) and let Step 3 recreate it (full re-sync,
# ~15-25 min). Use append/MERGE instead of overwrite if you want the index to
# sync incrementally.

from pathlib import Path
import importlib.util
import os
import re

import pandas as pd
from pyspark.sql import functions as F

# ---- 1. Load the splitter functions from split_corpus.py ----
try:
    _nb_path = dbutils.notebook.entry_point.getContext().notebookPath().get()
    _src_dir = "/Workspace" + os.path.dirname(_nb_path)
except Exception:
    _src_dir = "/Workspace/Users/ehcwijaya@gmail.com/Chatbot/rag_current_bundle/src/rag_current_bundle"
SPLIT_CODE_PATH = os.path.join(_src_dir, "split_corpus.py")
print("split_corpus.py exists:", os.path.exists(SPLIT_CODE_PATH), "→", SPLIT_CODE_PATH)

_spec = importlib.util.spec_from_file_location("split_corpus", SPLIT_CODE_PATH)
split_corpus = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_corpus)

# ---- 2. Read AML PDFs and extract full text per document ----
pdf_raw_df = spark.sql("""
    SELECT
        path,
        ai_parse_document(content, map('version', '2.0')) AS parsed_content
    FROM read_files(
        '/Volumes/rag_demo/default/documents/',
        format => 'binaryFile'
    )
    WHERE NOT path LIKE '%company_policy.pdf'
""")

pdf_elements_df = pdf_raw_df.select(
    "path",
    F.expr("posexplode(try_cast(parsed_content:document:elements AS ARRAY<VARIANT>)) AS (pos, element)")
).select(
    "path",
    "pos",
    F.expr("try_cast(element:type AS STRING)").alias("etype"),
    F.expr("try_cast(element:content AS STRING)").alias("econtent"),
)

# Reconstruct each document's full text in order. Headings (title /
# section_header) are kept because the splitters rely on them
# ('Recommendation N', 'Criterion N.M', numbered items).
elements_pd = (
    pdf_elements_df
    .filter(F.col("etype").isin("title", "section_header", "text", "table"))
    .filter(F.col("econtent").isNotNull() & (F.trim("econtent") != ""))
    .orderBy("path", "pos")
    .select("path", "econtent")
    .toPandas()
)

docs = {}
for path, grp in elements_pd.groupby("path", sort=True):
    docs[path] = "\n".join(grp["econtent"].tolist())

# ---- 3. Split each document with the matching splitter ----
def _chunk_title(chunk: str) -> str:
    m = re.match(
        r"\s*(Recommendation \d+[^\n]*|Criterion \d+\.\d+[^\n]*|#{2,3}\s[^\n]+|\d+\.[^\n]+)",
        chunk,
    )
    if m:
        return m.group(1).strip()[:120]
    lines = [l for l in chunk.strip().splitlines() if l.strip()]
    return lines[0].strip()[:120] if lines else ""

rows = []
for path, text in docs.items():
    stem = Path(path).stem
    head = "\n".join(text.splitlines()[:20])

    if "fatf" in stem.lower():
        splitter = split_corpus.split_fatf
    elif re.search(r"(?m)^1\.", head):
        splitter = split_corpus.split_numbered
    elif re.search(r"(?m)^#{2,3}\s", head):
        splitter = split_corpus.split_markdown_headers
    else:
        splitter = split_corpus.split_by_blank_lines

    chunks = [c for c in splitter(text) if len(c) >= split_corpus.MIN_CHARS]
    for c in chunks:
        if len(c) > split_corpus.MAX_CHARS:
            print(f"  [warn] {stem}: chunk is {len(c)} chars (> {split_corpus.MAX_CHARS})")
        rows.append({"title": _chunk_title(c), "document": c, "source": stem})

for i, row in enumerate(rows):
    row["id"] = i + 1

_pdf = pd.DataFrame(rows)[["id", "title", "document", "source"]]
# id must be int32 — pandas' default int64 becomes BIGINT, which mismatches the
# delta-sync index's frozen INT primary key and breaks the sync.
_pdf["id"] = _pdf["id"].astype("int32")

chunks_df = spark.createDataFrame(_pdf)

# ---- 4. Save ----
chunks_df.display()

(chunks_df.write
   .format("delta")
   .mode("overwrite")
   .option("overwriteSchema", "true")
   .option("delta.enableChangeDataFeed", "true")
   .saveAsTable(TABLE_NAME))

print("Chunked AML table written successfully:", TABLE_NAME, "-", len(rows), "chunks")

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 2 — Ensure `demo_endpoint2` exists and is ONLINE

from databricks.vector_search.client import VectorSearchClient
import time

vsc = VectorSearchClient()

existing = {ep["name"] for ep in vsc.list_endpoints().get("endpoints", [])}

if VS_ENDPOINT not in existing:
    print(f"Creating endpoint '{VS_ENDPOINT}' ...")
    vsc.create_endpoint(name=VS_ENDPOINT, endpoint_type="STANDARD")
else:
    print(f"Endpoint '{VS_ENDPOINT}' already exists — reusing.")

state = None
for attempt in range(60):
    eps = vsc.list_endpoints().get("endpoints", [])
    m = next((ep for ep in eps if ep["name"] == VS_ENDPOINT), None)
    if m:
        state = m.get("endpoint_status", {}).get("state")
        if state == "ONLINE":
            break
    print(f"  [{attempt+1}/60] state={state} — waiting 10s...")
    time.sleep(10)

print("Final endpoint state:", state)
if state != "ONLINE":
    raise RuntimeError(f"Endpoint '{VS_ENDPOINT}' not ONLINE (state={state}).")

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
import time

vsc = VectorSearchClient()

# Ensure the index object exists (create if missing)
try:
    idx = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=INDEX_NAME)
    print(f"Index '{INDEX_NAME}' already exists — reusing.")
except Exception:
    print(f"Creating index '{INDEX_NAME}' on '{VS_ENDPOINT}' ...")
    vsc.create_delta_sync_index(
        endpoint_name=VS_ENDPOINT,
        index_name=INDEX_NAME,
        source_table_name=TABLE_NAME,
        pipeline_type="TRIGGERED",
        primary_key="id",
        embedding_source_column="document",
        embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
    )
    # give it a moment to register before get_index
    time.sleep(15)
    idx = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=INDEX_NAME)

# --- wait for READY with real status logging ---
ready = False
for attempt in range(1, 91):          # 90 × 10s = 15 min
    try:
        status = vsc.get_index(
            endpoint_name=VS_ENDPOINT, index_name=INDEX_NAME
        ).describe()["status"]

        state   = status.get("detailed_state")
        msg     = status.get("message", "")
        rows    = status.get("indexed_row_count", 0)
        is_rdy  = status.get("ready", False)

        print(f"[{attempt}/90] ready={is_rdy} state={state} rows={rows}")

        if is_rdy:
            ready = True
            print("Index READY.")
            break

        # Fail fast if the pipeline reports a hard failure
        if state and "FAILED" in state:
            raise RuntimeError(
                f"Index pipeline failed. state={state} message={msg}"
            )

    except RuntimeError:
        raise
    except Exception as e:
        print(f"[{attempt}/90] describe error: {e}")

    time.sleep(10)

if not ready:
    raise RuntimeError(
        f"Index '{INDEX_NAME}' did not become READY in 15 minutes. "
        f"Open the pipeline URL from status['message'] to inspect."
    )

print("Final status:", vsc.get_index(VS_ENDPOINT, INDEX_NAME).describe()["status"])

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 4 — Direct query against the index

idx = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=INDEX_NAME)
res = idx.similarity_search(
    query_text="FATF recommendations for Indonesia",
    columns=["id", "title", "document"],
    num_results=3,
)
for row in res["result"]["data_array"]:
    print(row)

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 5 — Verify LLM + embeddings

from databricks_langchain import ChatDatabricks, DatabricksEmbeddings

emb = DatabricksEmbeddings(endpoint=EMBEDDING_ENDPOINT)
print("Embedding dim:", len(emb.embed_query("test")))

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1, max_tokens=100)
print("LLM says:", llm.invoke("Reply with OK").content)

# COMMAND ----------

# DBTITLE 1,Step 6 — Verify agent.py (resolved next to this notebook)
# 1. Confirm the agent.py path is correct
# agent.py now lives next to this notebook inside the bundle
# (src/rag_current_bundle/). Resolve it relative to THIS notebook so it works
# both interactively and when the job runs the deployed copy under .bundle/.
import os
try:
    _nb_path = dbutils.notebook.entry_point.getContext().notebookPath().get()
    AGENT_CODE_PATH = "/Workspace" + os.path.dirname(_nb_path) + "/agent.py"
except Exception:
    AGENT_CODE_PATH = "/Workspace/Users/ehcwijaya@gmail.com/Chatbot/rag_current_bundle/src/rag_current_bundle/agent.py"
print("AGENT_CODE_PATH exists:", os.path.exists(AGENT_CODE_PATH), "→", AGENT_CODE_PATH)

# 2. Confirm the file references the AML index, not the old products one
with open(AGENT_CODE_PATH, "r") as f:
    src = f.read()

assert "aml_index_v1" in src, (
    "agent.py still points to products_index_v2. "
    "Edit INDEX_NAME to aml_index_v1, then re-run."
)
assert "mlflow.models.set_model(RAGAgent())" in src, (
    "agent.py must end with mlflow.models.set_model(RAGAgent())."
)
print("agent.py OK")

# 3. Confirm the model file imports cleanly (catches syntax errors early)
import importlib.util, sys
spec = importlib.util.spec_from_file_location("agent_check", AGENT_CODE_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print("agent.py imports OK")

# COMMAND ----------

# DBTITLE 1,Step 6b — Ensure query-log Delta table exists
# ---- Query-log table ----
# agent.py appends one row per prediction (query, answer, retrieved doc
# IDs, latency, token usage). Created here so both notebook/eval runs
# (Spark path) and the serving endpoint (SQL-warehouse path) can write.
LOG_TABLE = f"{CATALOG}.{SCHEMA}.aml_query_logs"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
  query             STRING,
  answer            STRING,
  retrieved_doc_ids ARRAY<STRING>,
  latency_ms        DOUBLE,
  input_tokens      INT,
  output_tokens      INT,
  logged_at         TIMESTAMP
)
""")

print("Log table ready:", LOG_TABLE)

# COMMAND ----------

# DBTITLE 1,Step 7 — Log model to MLflow + register in Unity Catalog
# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 7 — Log model to MLflow + register in Unity Catalog

import mlflow
from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)

# Query logging (updated 2026-12-08): logging lives in the FastAPI app layer
# (rag-fastapi-app), which writes aml_query_logs rows using its own service
# principal (granted MODIFY on the table + CAN_USE on the warehouse). The
# model (v6+) returns the log fields in each prediction payload, so no
# table/warehouse resources are needed here.

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

input_example = {
    "input": "What are Indonesia's AML/CFT technical compliance deficiencies?",
    "chat_history": [],
}

with mlflow.start_run(run_name="rag_agent_log"):
    logged_model = mlflow.pyfunc.log_model(
        python_model=AGENT_CODE_PATH,
        name="rag_agent",
        input_example=input_example,
        resources=[
            DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
            DatabricksVectorSearchIndex(index_name=INDEX_NAME),
        ],
        pip_requirements=[
            "mlflow[databricks]>=3.4.0",
            "langchain==0.3.27",
            "langchain-core",
            "databricks-langchain",
            "databricks-sdk",
            "databricks-vectorsearch",
        ],
    )

    registered = mlflow.register_model(
        model_uri=logged_model.model_uri,
        name=MODEL_NAME,
    )

print(f"Registered {MODEL_NAME} version {registered.version}")

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 8 — Load latest version + define `predict_fn`

import mlflow, pandas as pd
from mlflow import MlflowClient

client   = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
latest   = max(int(v.version) for v in versions)
model_uri = f"models:/{MODEL_NAME}/{latest}"
print("Loading:", model_uri)

model = mlflow.pyfunc.load_model(model_uri)

def predict_fn(input, chat_history):
    df = pd.DataFrame([{"input": input, "chat_history": chat_history}])
    out = model.predict(df)
    response = out[0]
    if isinstance(response, dict):
        response = response.get("output", str(response))
    return str(response)

print(predict_fn("What are the FATF recommendations for Indonesia?", []))

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 9 — Evaluation dataset

import pandas as pd

eval_set = pd.DataFrame({
    "inputs": [
        {"input": "What are Indonesia's AML/CFT deficiencies?",               "chat_history": []},
        {"input": "What does OJK Regulation No. 8 of 2023 cover?",           "chat_history": []},
        {"input": "What are the main money laundering threats in Indonesia?",  "chat_history": []},
    ]
})
eval_set

# COMMAND ----------

# COMMAND ----------
# MAGIC %md
# MAGIC ## Step 10 — Evaluate

from mlflow.genai import evaluate
from mlflow.genai.scorers import RelevanceToQuery, Safety, Guidelines

scorers = [
    RelevanceToQuery(),
    Safety(),
    Guidelines(
        name="aml_sources",
        guidelines="Return true if the response is grounded in the AML/CFT documents (FATF, OJK, PPATK, World Bank), false otherwise.",
    ),
    Guidelines(
        name="groundedness",
        guidelines=(
            "Return 1 if the response only uses AML/CFT content from the corpus "
            "(FATF Indonesia reports, OJK Regulation No. 8 of 2023, PPATK threat mapping, "
            "World Bank training materials); 0 if it invents facts."
        ),
    ),
    Guidelines(
        name="helpfulness",
        guidelines="Rate 1-5 how helpful the response is for the user question.",
    ),
]

mlflow.set_experiment("/Shared/rag_agent_eval")

with mlflow.start_run(run_name="rag_eval"):
    results = evaluate(
        data=eval_set,
        predict_fn=predict_fn,
        scorers=scorers,
    )

print(results.metrics)

# COMMAND ----------

# DBTITLE 1,Step 13 — Wait for endpoint
import time
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

for _ in range(60):
    try:
        ep = w.serving_endpoints.get(SERVING_ENDPOINT_NAME)
        state = ep.state.ready
        update_state = ep.state.config_update
        
        print(f"State: {state} | Update: {update_state}")
        
        if state.value == "READY" and update_state.value == "NOT_UPDATING":
            print("Endpoint is fully updated and READY!")
            break
    except Exception as e:
        print(f"Waiting for endpoint to respond... {e}")
        
    time.sleep(15)

# COMMAND ----------

# DBTITLE 1,Step 14 — Deploy/update serving endpoint
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ServedModelInput
from mlflow import MlflowClient

client = MlflowClient()
versions = client.search_model_versions(f"name='{MODEL_NAME}'")
latest_version = max(int(v.version) for v in versions)

w = WorkspaceClient()
served_model = ServedModelInput(
    model_name=MODEL_NAME,
    model_version=str(latest_version),
    workload_size="Small",
    scale_to_zero_enabled=True
)

# Update the endpoint if it exists, CREATE it if it was deleted
try:
    w.serving_endpoints.update_config(name=SERVING_ENDPOINT_NAME, served_models=[served_model])
    print(f"Update to version {latest_version} triggered.")
except Exception:
    w.serving_endpoints.create(name=SERVING_ENDPOINT_NAME, served_models=[served_model])
    print(f"Endpoint created with version {latest_version}.")

# COMMAND ----------

# DBTITLE 1,Step 15 — Wait for endpoint & test agent
import time
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
endpoint_name = SERVING_ENDPOINT_NAME

# 1. Wait for the endpoint to be READY
print("Checking endpoint status...")
for _ in range(60):
    ep = w.serving_endpoints.get(endpoint_name)
    if ep.state.ready.value == "READY" and ep.state.config_update.value == "NOT_UPDATING":
        print("Endpoint is READY!")
        break
    print(f"State: {ep.state.ready} | Updating: {ep.state.config_update}")
    time.sleep(15)
else:
    print("Endpoint is taking too long. Please check the UI.")

# 2. Ask the questions
questions = [
    "What are Indonesia's AML/CFT deficiencies?",
    "What does OJK Regulation No. 8 of 2023 cover?",
    "What are the main money laundering threats in Indonesia?",
    "What does the FATF recommend for correspondent banking?"
]

print("\n--- Testing Agent ---")
for q in questions:
    resp = w.serving_endpoints.query(
        name=endpoint_name,
        dataframe_records=[{"input": q, "chat_history": []}],
    )
    
    # Safely extract the answer
    prediction = resp.predictions[0]
    answer = prediction.get("output", str(prediction)) if isinstance(prediction, dict) else str(prediction)
    
    print(f"Q: {q}")
    print(f"A: {answer}")
    print("-" * 60)

# COMMAND ----------

from mlflow.genai.scorers import (
    RetrievalGroundedness,   # Checks if the answer is supported by the retrieved context (groundedness)
    RelevanceToQuery,        # Checks if the answer directly addresses the user's question
    Safety,                  # Checks if the content is safe
    Guidelines,              # Custom rules (keep your product_match, etc.)
)

scorers = [
    RetrievalGroundedness(),   # Core groundedness metric [citation:4][citation:7]
    RelevanceToQuery(),        # Answer relevance [citation:1]
    Safety(),
    # Custom Guidelines can remain, but groundedness no longer needs to be handwritten
    Guidelines(
        name="aml_sources",
        guidelines="Return true if the response is grounded in the AML/CFT documents (FATF, OJK, PPATK, World Bank), false otherwise.",
    ),
]

# COMMAND ----------

import mlflow
from mlflow.genai import evaluate
from mlflow.genai.scorers import RelevanceToQuery, Safety, RetrievalGroundedness

# 1. Define the evaluators you want to use
scorers = [
    RelevanceToQuery(),        # Answer relevance
    Safety(),                  # Content safety
    RetrievalGroundedness(),   # Whether the answer is supported by the retrieved context (checking for hallucinations)
]

# 2. Execute evaluation
# Ensure predict_fn was successfully defined and loaded in the previous steps
with mlflow.start_run(run_name="rag_eval_run") as run:
    results = evaluate(
        data=eval_set,
        predict_fn=predict_fn,
        scorers=scorers,
    )

# 3. Obtain aggregated scores
print(results.metrics)
# Example output: {'relevance_to_query/mean': 0.95, 'safety/mean': 1.0, 'retrieval_groundedness/mean': 0.88}

# COMMAND ----------

import pandas as pd
pd.set_option("display.max_colwidth", None)

df = results.result_df
for i, row in df.iterrows():
    print(f"===== Row {i} =====")
    print("Q:", row["request"])
    print("A:", row["response"])
    print("Groundedness:", row["retrieval_groundedness/value"])
    print("Why:", row["retrieval_groundedness/rationale"])
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC **LangChain is an open-source framework focused on tooling for building applications and agents powered by large language models. It provides both libraries and hosted products that help developers move from prototype to production for things like RAG systems, chatbots, and complex, multi-step AI agents.**

# COMMAND ----------

# MAGIC %md
# MAGIC **Why LangChain is used here**
# MAGIC
# MAGIC Without LangChain, you’d have to manually:
# MAGIC
# MAGIC -Call the LLM
# MAGIC
# MAGIC -Decide when to search
# MAGIC
# MAGIC -Call the vector index
# MAGIC
# MAGIC -Inject results into prompts
# MAGIC
# MAGIC -Handle tool logic
# MAGIC
# MAGIC LangChain does all of this orchestration for you.

# COMMAND ----------

# MAGIC %md
# MAGIC # Check the agent.py file for the code

# COMMAND ----------

# MAGIC %md
# MAGIC ###  Package your RAG pipeline as an MLflow model and register it in Unity Catalog so it can be deployed and used like an API.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Create Evaluation Dataset
# MAGIC
# MAGIC Each row represents a test case 
# MAGIC
# MAGIC The "inputs" key MUST match the predict_fn argument
# MAGIC
# MAGIC This is critical for MLflow GenAI evaluation

# COMMAND ----------

# MAGIC %md
# MAGIC ### Define Predict Function
# MAGIC
# MAGIC predict_fn is the bridge between MLflow evaluation and your model
# MAGIC
# MAGIC MLflow will call this function for each row in the dataset
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Define Evaluation Metrics
# MAGIC
# MAGIC Built-in metrics (LLM-as-a-judge) and Custom Metrics
# MAGIC
# MAGIC These evaluate general quality of responses
# MAGIC
# MAGIC Built-in metrics evaluate the RAG component:
# MAGIC - Did we retrieve relevant documents?
# MAGIC - Is the answer grounded in retrieved context?
# MAGIC
# MAGIC Custom metrics allow us to evaluate business-specific requirements
# MAGIC (product correctness, hallucination, helpfulness etc)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run evaluation
# MAGIC
# MAGIC This runs LLM-based evaluation:
# MAGIC Each response is judged by another model (LLM-as-a-judge)

# COMMAND ----------

# MAGIC %md
# MAGIC ### View Results

# COMMAND ----------

# MAGIC %md
# MAGIC ### Deploy Model
# MAGIC
# MAGIC Option 1: Generic Model Serving → simple API endpoint
# MAGIC
# MAGIC Option 2: Agent Framework → full GenAI app (Review App + feedback + tracing)