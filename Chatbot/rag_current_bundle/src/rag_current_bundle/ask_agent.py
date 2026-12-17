# Databricks notebook source
# DBTITLE 1,About this notebook
# MAGIC %md
# MAGIC # MAGIC %md
# MAGIC # MAGIC ## Ask the deployed RAG agent (fast — no installs, no rebuild)
# MAGIC # MAGIC 
# MAGIC # MAGIC The agent lives in the `rag-agent-endpoint` serving endpoint, which stays deployed by itself.
# MAGIC # MAGIC You only need to run `main` when the DATA or agent CODE changes — not to chat with it.
# MAGIC # MAGIC 
# MAGIC # MAGIC This notebook needs no `%pip install`: the databricks SDK is preinstalled.
# MAGIC # MAGIC Just attach any serverless compute and run.

# COMMAND ----------

# DBTITLE 1,ask() helper
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

ENDPOINT = "rag-agent-endpoint"

def ask(question: str, chat_history: list | None = None) -> str:
    """Ask the deployed agent a question."""
    chat_history = chat_history or []
    resp = w.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=[{"input": question, "chat_history": chat_history}],
    )
    prediction = resp.predictions[0]
    return prediction.get("output", str(prediction)) if isinstance(prediction, dict) else str(prediction)

# COMMAND ----------

# DBTITLE 1,Ask a question
# Ask anything — edit the question and re-run this cell
print(ask("Do you sell wireless mice?"))

# COMMAND ----------

# DBTITLE 1,Run all test questions
# Full test suite (same questions as main.ipynb Step 15)
questions = [
    "Do you sell wireless mice?",
    "What is the secret promotional code for this quarter?",
    "Can I use the remote work stipend to buy a gaming laptop?",
    "How long is the warranty on mechanical keyboards?",
]

for q in questions:
    print(f"Q: {q}")
    print(f"A: {ask(q)}")
    print("-" * 60)

# COMMAND ----------

