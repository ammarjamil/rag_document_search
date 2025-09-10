# app.py
import os, uuid, re, math, textwrap
from typing import List, Dict, Iterable, Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.middleware.cors import CORSMiddleware

from langchain_groq import ChatGroq
from langchain.schema import SystemMessage, HumanMessage

# --- File loaders ---
from pypdf import PdfReader
from docx import Document as DocxDocument

# --- Embeddings + Vector DB ---
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

# ------------ Helpers ------------
def batched(seq: List[str], batch_size: int):
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]

def safe_getenv_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")

# ------------ Loaders ------------
def load_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return "\n".join(pages)

def load_text_from_docx(path: str) -> str:
    doc = DocxDocument(path)
    return "\n".join(p.text for p in doc.paragraphs)

def load_text(path: str) -> str:
    ext = path.lower().split(".")[-1]
    if ext == "pdf":
        return load_text_from_pdf(path)
    if ext == "docx":
        return load_text_from_docx(path)
    raise ValueError("Only .pdf and .docx are supported.")

# ------------ Chunking ------------
def chunk_text(
    text: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> List[str]:
    text = re.sub(r"\n{2,}", "\n\n", text or "").strip()
    if not text:
        return []

    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], []

    def flush_cur():
        if cur:
            joined = "\n\n".join(cur).strip()
            if joined:
                chunks.append(joined)

    cur_len = 0
    for p in paras:
        if cur_len + len(p) + 2 <= chunk_size:
            cur.append(p)
            cur_len += len(p) + 2
        else:
            if not cur:
                # paragraph itself is huge: hard-slice
                for start in range(0, len(p), chunk_size):
                    part = p[start : start + chunk_size]
                    if part.strip():
                        chunks.append(part.strip())
                cur_len = 0
            else:
                flush_cur()
                # overlap using tail characters for minimal context glue
                if chunk_overlap > 0 and chunks:
                    tail = chunks[-1][-chunk_overlap:]
                    cur = [tail, p][:2]
                    cur_len = sum(len(x) for x in cur) + 1
                else:
                    cur = [p]
                    cur_len = len(p)
    flush_cur()
    return chunks

# ------------ Chroma ------------
def get_collection(persist_dir: str = "./chroma_db", collection_name: str = "docs"):
    os.makedirs(persist_dir, exist_ok=True)
    client = chromadb.Client(
        Settings(
            persist_directory=persist_dir,
            is_persistent=True,
            anonymized_telemetry=False,
        )
    )
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2",
        normalize_embeddings=True,
    )
    try:
        return client.get_collection(collection_name, embedding_function=ef)
    except Exception:
        return client.create_collection(collection_name, embedding_function=ef)

# ------------ Indexing ------------
def index_file(path: str, collection, batch_size: int = 128) -> Dict:
    full_text = load_text(path)
    chunks = chunk_text(full_text)
    base_id = str(uuid.uuid4())[:8]

    total = len(chunks)
    if total == 0:
        return {"count": 0, "base_id": base_id, "source": os.path.basename(path)}

    start_idx = 0
    for batch in batched(chunks, batch_size):
        ids = [f"{base_id}-{i}" for i in range(start_idx, start_idx + len(batch))]
        metadatas = [
            {"source": os.path.basename(path), "chunk": i}
            for i in range(start_idx, start_idx + len(batch))
        ]
        collection.add(documents=batch, ids=ids, metadatas=metadatas)
        start_idx += len(batch)

    return {"count": total, "base_id": base_id, "source": os.path.basename(path)}

# ------------ Retrieval ------------
def retrieve(query: str, collection, k: int = 5, where: Dict = None) -> List[Dict]:
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
        where=where or {},   # <- add this line
    )
    ids = res.get("ids", [[]])[0]
    docs, n = [], len(res["documents"][0]) if res.get("documents") else 0
    for i in range(n):
        docs.append({
            "id": ids[i] if i < len(ids) else None,
            "text": res["documents"][0][i],
            "meta": res["metadatas"][0][i],
            "score": res["distances"][0][i],
        })
    return docs

# ------------ Prompt build + LLM ------------
def build_context(chunks: List[Dict], max_chars: int = 12000) -> str:
    lines, cur = [], 0
    for c in chunks:
        ident = c.get("id") or f"{c['meta'].get('source')}#{c['meta'].get('chunk')}"
        block = f"[{ident}] {c['text'].strip()}"
        if cur + len(block) + 2 > max_chars:
            break
        lines.append(block)
        cur += len(block) + 2
    joined = "\n\n".join(lines)
    return (
        "You are a careful assistant. Use ONLY the context below to answer the user's question.\n"
        "If the answer isn't in the context, say you don't have enough information.\n\n"
        f"Context:\n{joined}"
    )

def ask_chatgroq(query: str, context: str) -> str:
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    client = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model=model, temperature=0.2)
    messages = [SystemMessage(content=context), HumanMessage(content=query)]
    ai = client.invoke(messages)
    if safe_getenv_bool("DEBUG", False):
        with open("response.txt", "w", encoding="utf-8") as f:
            f.write(ai.content)
    return getattr(ai, "content", "").strip()

def rag_answer(query: str, collection, k: int = 8, where: Dict = None) -> str:
    top = retrieve(query, collection, k=k, where=where)
    ctx = build_context(top)
    if safe_getenv_bool("DEBUG", False):
        with open("prompt.txt", "w", encoding="utf-8") as f:
            f.write(ctx)
    return ask_chatgroq(query, ctx)

# ------------ FastAPI app ------------
app = FastAPI(title="RAG Uploader (PDF/DOCX) with LLM Answer")

# CORS if you need to call from other origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Create (or open) the persistent collection once
COLLECTION = get_collection(persist_dir="./chroma_db", collection_name="my_docs")

def page(template_body: str) -> HTMLResponse:
    # Very small, embedded template to avoid separate files
    base = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG Uploader</title>
  <meta name="viewport" content="width=device-width,initial-scale=1">

  <style>
    :root {{
      --bg:#0b1020; --card:#121a33; --text:#e6e9f2; --muted:#9aa4c7; --acc:#4a8bff; --ok:#22c55e; --err:#ef4444;
      --radius:18px;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 32px; background: linear-gradient(160deg, #0b1020, #0b1228 40%, #0b1020);
      color: var(--text); font: 16px/1.55 system-ui, -apple-system, Segoe UI, Roboto, Inter, "Helvetica Neue", Arial, "Noto Sans", "Liberation Sans", sans-serif;
    }}
    .wrap {{ max-width: 960px; margin: 0 auto; }}
    .card {{
      background: radial-gradient(1200px 400px at 10% -10%, rgba(74,139,255,.15), transparent 40%),
                  radial-gradient(800px 400px at 110% -20%, rgba(34,197,94,.12), transparent 40%),
                  var(--card);
      border: 1px solid rgba(255,255,255,.06);
      border-radius: var(--radius);
      padding: 24px;
      box-shadow: 0 10px 40px rgba(0,0,0,.25);
    }}
    h1 {{ margin: 0 0 8px 0; font-size: 28px; letter-spacing: .3px; }}
    p.lead {{ color: var(--muted); margin-top: 0; }}
    form .row {{ display: grid; gap: 16px; grid-template-columns: 1fr; }}
    .field {{ display: grid; gap: 6px; }}
    label {{ font-weight: 600; color: #cbd5e1; }}
    input[type="file"], textarea, input[type="text"] {{
      width: 100%; padding: 12px 14px; background: #0d1430; color: var(--text);
      border: 1px solid rgba(255,255,255,.08); border-radius: 12px; outline: none;
    }}
    textarea {{ min-height: 110px; resize: vertical; }}
    .actions {{ display:flex; gap:12px; align-items:center; }}
    button {{
      background: linear-gradient(180deg, #5c9bff, #3a7bff);
      border: none; color: white; font-weight: 700; padding: 12px 18px; border-radius: 12px;
      cursor: pointer; box-shadow: 0 6px 18px rgba(74,139,255,.35);
    }}
    .btn-ghost {{
      background: transparent; border: 1px solid rgba(255,255,255,.14); color: var(--text);
      padding: 8px 12px; border-radius: 10px; font-weight: 600; cursor: pointer;
    }}
    .pill {{ padding: 6px 10px; border-radius: 999px; font-size: 12px; border:1px solid rgba(255,255,255,.1); color: var(--muted); }}
    .sep {{ height: 1px; background: rgba(255,255,255,.08); margin: 18px 0; }}
    footer {{ margin-top: 30px; color: var(--muted); font-size: 13px; text-align:center; }}
    a {{ color: #8ab4ff; text-decoration: none; }}

    /* ===== New: Answer Card polish ===== */
    .answer-card {{
      margin-top: 8px;
      background: linear-gradient(180deg, rgba(138, 180, 255, .05), rgba(34, 197, 94, .04)) padding-box,
                  linear-gradient(120deg, rgba(138,180,255,.45), rgba(34,197,94,.45)) border-box,
                  #0d1430;
      border: 1px solid transparent;
      border-radius: 16px;
      box-shadow: 0 14px 40px rgba(0,0,0,.35);
      overflow: hidden;
    }}
    .answer-header {{
      display:flex; align-items:center; justify-content:space-between;
      padding: 14px 16px; gap: 12px; background: rgba(255,255,255,.02);
      border-bottom: 1px solid rgba(255,255,255,.06);
    }}
    .answer-title {{ display:flex; align-items:center; gap:10px; font-weight:800; letter-spacing:.2px; }}
    .answer-title .dot {{
      width:10px; height:10px; border-radius:999px; background: var(--ok); box-shadow: 0 0 10px rgba(34,197,94,.6);
    }}
    .answer-toolbar {{ display:flex; gap:8px; align-items:center; }}
    .badge {{
      font-size: 12px; font-weight:700; padding: 4px 8px; border-radius: 999px;
      background: rgba(74,139,255,.18); border:1px solid rgba(74,139,255,.35); color:#cfe2ff;
    }}
    .meta-row {{
      display:flex; flex-wrap:wrap; gap:8px; padding: 10px 16px; color: var(--muted);
      border-bottom: 1px dashed rgba(255,255,255,.08);
    }}
    .answer-body {{
      white-space: pre-wrap;
      padding: 16px; background: #0b1330;
      border-top: 1px solid rgba(255,255,255,.04);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
      line-height: 1.7; font-size: 15.5px;
      position: relative;
    }}
    .answer-body.clamp {{
      max-height: 360px; overflow: hidden;
    }}
    .answer-body.clamp::after {{
      content:""; position:absolute; left:0; right:0; bottom:0; height:80px;
      background: linear-gradient(180deg, rgba(11,19,48,0), #0b1330 70%);
    }}
    .sr-only {{ position:absolute; left:-10000px; width:1px; height:1px; overflow:hidden; }}
    @media (min-width: 720px) {{
      form .row {{ grid-template-columns: 1.1fr 1fr; }}
    }}
  </style>

  <script>
    function copyAnswer() {{
      const el = document.getElementById('answer-text');
      if (!el) return;
      navigator.clipboard.writeText(el.innerText || '').then(() => {{
        const btn = document.getElementById('copyBtn');
        if (!btn) return;
        const old = btn.innerText;
        btn.innerText = 'Copied!';
        setTimeout(() => (btn.innerText = old), 1200);
      }});
    }}
    function downloadAnswer() {{
      const el = document.getElementById('answer-text');
      const text = (el?.innerText || '').trim();
      const blob = new Blob([text], {{ type: 'text/plain' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'answer.txt';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(a.href);
    }}
    function toggleAnswer() {{
      const el = document.getElementById('answer-text');
      const btn = document.getElementById('toggleBtn');
      if (!el || !btn) return;
      el.classList.toggle('clamp');
      btn.innerText = el.classList.contains('clamp') ? 'Expand' : 'Collapse';
    }}
  </script>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>RAG Uploader</h1>
      <p class="lead">Upload a PDF or Word file, ask your question, and get an LLM answer grounded in your document.</p>
      {template_body}
    </div>
    <footer>Using ChromaDB + MiniLM embeddings &middot; ChatGroq LLM</footer>
  </div>
</body>
</html>"""
    return HTMLResponse(base)

@app.get("/", response_class=HTMLResponse)
def get_form(msg: Optional[str] = None):
    info = f'<span class="pill">{msg}</span>' if msg else ""
    body = f"""
    
<form action="/process" method="post" enctype="multipart/form-data">
  <div class="row">
    <div class="field">
      <label for="file">Document (PDF or DOCX)</label>
      <input id="file" name="file" type="file" accept=".pdf,.docx" required>
      <div class="meta">We index your document into a local Chroma collection for retrieval.</div>
    </div>
    <div class="field">
      <label for="question">Your question</label>
      <textarea id="question" name="question" placeholder="e.g., What are the key features of the project?">Explain what are Key Features mention regaring Food Image Calorie Estimation project in this document</textarea>
      <div class="meta">The LLM will only use content retrieved from your uploaded file.</div>
    </div>
  </div>
  <div class="sep"></div>
  <div class="actions">
    <button type="submit">Analyze with LLM</button>
    {info}
  </div>
</form>
"""
    return page(body)

@app.post("/process", response_class=HTMLResponse)
async def process_file(
    file: UploadFile = File(...),
    question: str = Form("Summarize the key points"),
):
    # Validate extension
    filename = file.filename or "upload"
    ext = filename.lower().split(".")[-1]
    if ext not in {"pdf", "docx"}:
        return get_form(msg="Only .pdf or .docx are supported.")

    # Save to disk
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:12]}.{ext}")
    with open(save_path, "wb") as f:
        f.write(await file.read())
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    # Index & ask
    try:
        stats = index_file(save_path, COLLECTION, batch_size=128)
        if stats["count"] == 0:
            answer = "I couldn't extract readable text from the document."
        else:
            # restrict retrieval to this file only
            where = {"source": stats["source"]}
            answer = rag_answer(question, COLLECTION, k=12, where=where)
    except Exception as e:
        answer = f"An error occurred while processing: {e}"

    # Render result
    body = f"""
<form action="/process" method="post" enctype="multipart/form-data">
  <div class="row">
    <div class="field">
      <label for="file">Document (PDF or DOCX)</label>
      <input id="file" name="file" type="file" accept=".pdf,.docx" required>
      <div class="meta">Indexed <strong>{stats.get('count', 0)}</strong> chunk(s) from <strong>{stats.get('source', filename)}</strong>.</div>
    </div>
    <div class="field">
      <label for="question">Your question</label>
      <textarea id="question" name="question">{question}</textarea>
      <div class="meta">Ask a follow-up question or upload a new document.</div>
    </div>
  </div>
  <div class="sep"></div>
  <div class="actions">
    <button type="submit">Analyze again</button>
    <span class="pill">Ready</span>
  </div>
</form>

<div class="sep"></div>

<h2 class="sr-only">Answer</h2>
<div class="answer-card">
  <div class="answer-header">
    <div class="answer-title">
      <span class="dot"></span>
      <span>LLM Answer</span>
      <span class="badge">Grounded</span>
    </div>
    <div class="answer-toolbar">
      <button type="button" id="copyBtn" class="btn-ghost" onclick="copyAnswer()">Copy</button>
      <button type="button" class="btn-ghost" onclick="downloadAnswer()">Download</button>
      <button type="button" id="toggleBtn" class="btn-ghost" onclick="toggleAnswer()">Expand</button>
    </div>
  </div>

  <div class="meta-row">
    <span class="pill">Model: {model_name}</span>
    <span class="pill">Chunks indexed: {stats.get('count', 0)}</span>
    <span class="pill">Source: {stats.get('source', filename)}</span>
  </div>

  <div id="answer-text" class="answer-body clamp">{html_escape(answer)}</div>
</div>
"""
    return page(body)

def html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
