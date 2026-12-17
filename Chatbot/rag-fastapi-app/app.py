"""FastAPI wrapper for the deployed RAG agent (rag-agent-endpoint)."""

import json
import os
import re
import time

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from databricks.sdk import WorkspaceClient

app = FastAPI(title="RAG Product Agent API", version="1.0")

# In Databricks Apps the SDK authenticates automatically (on behalf of the user)
w = WorkspaceClient()

ENDPOINT = "rag-agent-endpoint"

# Query logging (2026-12-08): the model (v6) returns the log fields in each
# prediction; this app writes the row to aml_query_logs after responding.
# Logging moved here from inside the model because serving-time writes from
# the endpoint failed on permissions. The app's service principal has been
# granted SELECT/MODIFY on this table and CAN_USE on the warehouse.
LOG_TABLE = "rag_demo.default.aml_query_logs"
LOG_WAREHOUSE_ID = "a13fa51ba9df9d4a"  # Serverless Starter Warehouse

# API key injected from the Databricks secret (secret resource in app.yaml).
# Every request to a protected endpoint must send header: X-API-Key: <key>
API_KEY = os.environ.get("BOT_API_KEY")


def verify_api_key(x_api_key: str = Header(...)):
    """Reject requests without a valid X-API-Key header."""
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")



LEAK_MARKER = "<function="


def _query_agent(question: str, chat_history: list | None) -> dict:
    """One round-trip to the deployed RAG agent."""
    resp = w.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=[{"input": question, "chat_history": chat_history or []}],
    )
    prediction = resp.predictions[0]
    return prediction if isinstance(prediction, dict) else {"output": str(prediction)}


def ask_agent(question: str, chat_history: list | None = None) -> dict:
    """Query the deployed RAG agent. Returns the full prediction payload —
    since model v6 this includes the log fields (retrieved_doc_ids,
    latency_ms, input_tokens, output_tokens) alongside 'output'.

    Known model quirk (observed 2026-12-14): for some phrasings (e.g.
    "what is aml") the model writes Llama's legacy <function=...> tool-call
    syntax as visible text instead of executing the retrieval tool — the
    answer then contains raw JSON and no retrieval happened (ungrounded).
    Detect that and retry once with a retrieval-forcing prefix, which
    reliably produces a grounded, leak-free answer. If the retry still
    leaks, strip the raw tool-call block and flag the answer."""
    prediction = _query_agent(question, chat_history)
    if LEAK_MARKER not in str(prediction.get("output", "")):
        return prediction
    retry = _query_agent(
        "Answer from the AML/CFT document corpus: " + question, chat_history
    )
    if LEAK_MARKER not in str(retry.get("output", "")):
        return retry
    # Both attempts leaked: strip the raw tool-call block so no function
    # syntax reaches the chat, and flag that the answer may be ungrounded.
    for pred in (retry, prediction):
        cleaned = re.sub(
            r"<function=.*?>\s*\{.*?\}\s*</function>",
            "",
            str(pred.get("output", "")),
            flags=re.DOTALL,
        ).strip()
        if cleaned:
            pred["output"] = (
                cleaned
                + "\n\n⚠️ Retrieval failed for this question — the answer may be incomplete."
            )
            return pred
    return prediction


def _sql_quote(value) -> str:
    """SQL string literal (single quotes doubled). Same escaping as agent.py."""
    return "'" + str(value).replace("'", "''") + "'"


def write_log_row(question: str, prediction: dict, latency_ms: float) -> None:
    """Append one row to aml_query_logs. Runs as a FastAPI background task
    AFTER the response is sent, so logging never blocks the chat. Failures
    are printed (visible in the app logs) but do not break the user.
    `latency_ms` (app-side, end-to-end) is only a fallback — the model's own
    inference latency from the prediction payload is preferred."""
    latency = prediction.get("latency_ms") or latency_ms
    doc_ids = ", ".join(
        _sql_quote(i) for i in (prediction.get("retrieved_doc_ids") or [])
    )
    sql = (
        f"INSERT INTO {LOG_TABLE} "
        "(query, answer, retrieved_doc_ids, latency_ms, "
        "input_tokens, output_tokens, logged_at) VALUES ("
        f"{_sql_quote(question)}, {_sql_quote(prediction.get('output', ''))}, "
        f"ARRAY({doc_ids}), {float(latency)}, "
        f"{int(prediction.get('input_tokens') or 0)}, "
        f"{int(prediction.get('output_tokens') or 0)}, current_timestamp())"
    )
    try:
        resp = w.statement_execution.execute_statement(
            sql, warehouse_id=LOG_WAREHOUSE_ID, wait_timeout="50s"
        )
        state = resp.status.state if resp.status else None
        if state is not None and state.value != "SUCCEEDED":
            print(
                f"query-log: insert ended in state {state.value} — "
                f"{getattr(resp.status, 'error', None)}"
            )
    except Exception as e:
        print(f"query-log: failed to write row ({e})")


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Indonesia AML Compliance Bot</title>

<style>
  body {
    font-family: system-ui, sans-serif;
    max-width: 700px;
    margin: 40px auto;
    padding: 0 15px;
    background: #f5f5f7;
  }

  h2 {
    text-align: center;
    color: #172554;
  }

  .subtitle {
    text-align: center;
    color: #666;
    font-size: 14px;
  }

  #chat {
    background: white;
    border-radius: 12px;
    padding: 20px;
    min-height: 250px;
    box-shadow: 0 1px 4px rgba(0,0,0,.1);
    overflow-wrap: anywhere;
  }

  #chat p {
    margin: 10px 0;
    line-height: 1.5;
  }

  .you { color: #555; }
  .bot { color: #111; font-weight: 500; }

  .role-section {
    margin: 15px 0;
  }

  select {
    width: 100%;
    padding: 12px;
    border: 1px solid #ccc;
    border-radius: 8px;
    font-size: 15px;
    background: white;
  }

  .row {
    display: flex;
    gap: 8px;
    margin-top: 12px;
  }

  input {
    flex: 1;
    min-width: 0;
    padding: 12px;
    border: 1px solid #ccc;
    border-radius: 8px;
    font-size: 15px;
  }

  button {
    padding: 12px 20px;
    border: none;
    border-radius: 8px;
    background: #1d4ed8;
    color: white;
    font-size: 15px;
    cursor: pointer;
  }

  button:disabled {
    background: #ccc;
  }

  .notice {
    font-size: 12px;
    color: #666;
    margin-top: 15px;
    line-height: 1.5;
  }

  @media(max-width: 480px) {
    .row {
      flex-direction: column;
    }
  }
</style>
</head>

<body>

<h2>🛡️ Indonesia AML Compliance Bot</h2>

<p class="subtitle">
  Anti-Money Laundering & Counter-Terrorism Financing Assistant
</p>

<div class="role-section">
  <label for="role"><b>Select Your Professional Role:</b></label>
  <select id="role">
    <option value="Compliance Officer">Compliance Officer</option>
    <option value="Reporting Entity (Pihak Pelapor)">
      Reporting Entity (Pihak Pelapor)
    </option>
    <option value="Employee">Employee</option>
    <option value="Auditor">Auditor</option>
    <option value="General User">General User</option>
  </select>
</div>

<div id="chat" aria-live="polite"></div>

<div class="row">
  <input
    id="q"
    placeholder="Ask about AML regulations in Indonesia..."
    autocomplete="off"
  >
  <button id="btn" onclick="send()">Send</button>
</div>

<p class="notice">
  Disclaimer: This chatbot provides general regulatory information
  and compliance assistance, not formal legal advice. Verify
  applicable requirements against current official Indonesian
  regulations and regulator guidance.
</p>

<script>
// -------- Per-role conversations --------
  // Each role gets its own conversation. Switching the role switches the
  // displayed conversation, and every conversation keeps its own history.
  // The active role's history is sent to the agent as chat context, so
  // messages from one role's conversation never leak into another's.
  // Conversations persist in localStorage and survive page reloads.
  const STORE_KEY = 'amlChatConversations';

  let conversations = {};
  try {
    conversations = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
  } catch (e) {
    conversations = {};
  }

  function saveConversations() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(conversations));
    } catch (e) {
      // Storage full or unavailable — chat still works, history just
      // won't survive a reload.
    }
  }

  function getConversation(role) {
    if (!Array.isArray(conversations[role])) conversations[role] = [];
    return conversations[role];
  }

  function appendMessage(type, label, message) {
    const chat = document.getElementById('chat');
    const p = document.createElement('p');
    p.className = type;

    const b = document.createElement('b');
    b.textContent = label + ': ';

    p.appendChild(b);
    p.appendChild(document.createTextNode(message));
    chat.appendChild(p);
  }

  function renderConversation() {
    const chat = document.getElementById('chat');
    const role = document.getElementById('role').value;
    const conv = getConversation(role);

    chat.innerHTML = '';

    if (conv.length) {
      const divider = document.createElement('p');
      divider.className = 'you';
      divider.style.textAlign = 'center';
      divider.style.fontSize = '12px';
      divider.textContent = '— Conversation as ' + role + ' —';
      chat.appendChild(divider);
    } else {
      appendMessage(
        'bot',
        'AML Bot',
        'Welcome! I can help you understand Indonesian AML/CFT ' +
          'regulations, compliance obligations, customer due diligence, ' +
          'and suspicious transaction reporting. How can I assist you today?'
      );
    }

    conv.forEach(function (m) {
      if (m.role === 'user') {
        appendMessage('you', 'You (' + role + ')', m.content);
      } else {
        appendMessage('bot', 'AML Bot', m.content);
      }
    });
  }

  async function send() {
    const inp = document.getElementById('q');
    const btn = document.getElementById('btn');
    const role = document.getElementById('role').value;

    const q = inp.value.trim();

    if (!q || btn.disabled) return;

    const conv = getConversation(role);

    appendMessage('you', 'You (' + role + ')', q);
    conv.push({ role: 'user', content: q });
    saveConversations();

    // Prior turns of THIS role's conversation only. Keep the last 10
    // messages (5 exchanges) to bound the prompt size.
    const history = conv.slice(0, -1).slice(-10);

    inp.value = '';
    btn.disabled = true;
    btn.textContent = 'Thinking...';

    try {
      const params = new URLSearchParams({
        q: q,
        role: role,
        chat_history: JSON.stringify(history)
      });

      const r = await fetch('/ask?' + params.toString());

      if (!r.ok) {
        throw new Error('Server error: ' + r.status);
      }

      const j = await r.json();

      conv.push({
        role: 'assistant',
        content: j.answer || j.detail || 'No answer received.'
      });

    } catch (e) {
      conv.push({
        role: 'assistant',
        content: 'Unable to connect to the AML server. Please try again.'
      });
    }

    saveConversations();
    renderConversation();

    btn.disabled = false;
    btn.textContent = 'Send';
    inp.focus();
  }

  document.getElementById('role').addEventListener(
    'change',
    renderConversation
  );

  document.getElementById('q').addEventListener(
    'keydown',
    e => {
      if (e.key === 'Enter') send();
    }
  );

  renderConversation();
</script>

</body>
</html>
"""


class ChatRequest(BaseModel):
    question: str
    chat_history: list = []


class ChatResponse(BaseModel):
    answer: str


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/ask", response_model=ChatResponse)
def ask(
    q: str,
    background_tasks: BackgroundTasks,
    role: str = "General User",
    chat_history: str = "[]",
) -> ChatResponse:
    """Browser chat endpoint — protected by Databricks sign-in (no API key needed).

    `role` selects which client-side conversation the question belongs to (the
    browser keeps one conversation per role). `chat_history` is a JSON array
    of {"role": "user"|"assistant", "content": ...} turns from that role's
    conversation, passed through to the agent so follow-up questions keep
    their context.
    """
    try:
        try:
            history = json.loads(chat_history) if chat_history else []
        except ValueError:
            history = []
        if not isinstance(history, list):
            history = []
        started = time.time()
        prediction = ask_agent(q, history)
        latency_ms = round((time.time() - started) * 1000, 1)
        background_tasks.add_task(write_log_row, q, prediction, latency_ms)
        # Surface the real error so failures are debuggable from the browser
        return ChatResponse(answer=prediction.get("output", str(prediction)))
    except Exception as e:
        return ChatResponse(answer=f"⚠️ App error: {type(e).__name__}: {e}")


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
def chat(req: ChatRequest, background_tasks: BackgroundTasks) -> ChatResponse:
    try:
        started = time.time()
        prediction = ask_agent(req.question, req.chat_history)
        latency_ms = round((time.time() - started) * 1000, 1)
        background_tasks.add_task(write_log_row, req.question, prediction, latency_ms)
        return ChatResponse(answer=prediction.get("output", str(prediction)))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")
