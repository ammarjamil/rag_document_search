import os, uuid, re, textwrap, math
from typing import List, Dict, Iterable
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

# ---------- 0) Helpers ----------
def batched(seq: List[str], batch_size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), batch_size):
        yield seq[i:i + batch_size]

def safe_getenv_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")

# ---------- 1) Load & chunk a file ----------
def load_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    # Extract page-by-page to avoid holding extra objects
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
    raise ValueError("Only .pdf and .docx are supported in this example.")

def chunk_text(
    text: str,
    chunk_size: int = 1200,      # slightly larger chunks => fewer total chunks
    chunk_overlap: int = 150
) -> List[str]:
    # Normalize whitespace
    text = re.sub(r"\n{2,}", "\n\n", text or "").strip()
    if not text:
        return []

    # Prefer splitting on paragraph boundaries to keep chunks coherent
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
            # if a single paragraph is huge, hard-slice it
            if not cur:
                for start in range(0, len(p), chunk_size):
                    part = p[start:start + chunk_size]
                    if part.strip():
                        chunks.append(part.strip())
                cur_len = 0
            else:
                flush_cur()
                # start a new chunk, possibly with overlap from previous
                if chunk_overlap > 0 and chunks:
                    # take tail overlap from the last chunk
                    tail = chunks[-1][-chunk_overlap:]
                    cur = [tail, p][:2]
                    cur_len = sum(len(x) for x in cur) + 1
                else:
                    cur = [p]
                    cur_len = len(p)

    flush_cur()
    return chunks

# ---------- 2) Create / open a Chroma collection ----------
def get_collection(persist_dir: str = "./chroma_db", collection_name: str = "docs"):
    client = chromadb.Client(
        Settings(
            persist_directory=persist_dir,
            is_persistent=True,
            anonymized_telemetry=False,
        )
    )
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2",
        normalize_embeddings=True
    )
    try:
        return client.get_collection(collection_name, embedding_function=ef)
    except Exception:
        return client.create_collection(collection_name, embedding_function=ef)

# ---------- 3) Index a file into Chroma (BATCHEd) ----------
def index_file(path: str, collection, batch_size: int = 128) -> Dict:
    full_text = load_text(path)
    chunks = chunk_text(full_text)
    base_id = str(uuid.uuid4())[:8]

    total = len(chunks)
    if total == 0:
        return {"count": 0, "base_id": base_id, "source": os.path.basename(path)}

    # Add in batches to reduce peak RAM usage
    start_idx = 0
    for batch in batched(chunks, batch_size):
        ids = [f"{base_id}-{i}" for i in range(start_idx, start_idx + len(batch))]
        metadatas = [{"source": os.path.basename(path), "chunk": i} for i in range(start_idx, start_idx + len(batch))]
        collection.add(documents=batch, ids=ids, metadatas=metadatas)
        start_idx += len(batch)

    return {"count": total, "base_id": base_id, "source": os.path.basename(path)}

# ---------- 4) Retrieve top-k chunks ----------
def retrieve(query: str, collection, k: int = 5) -> List[Dict]:
    # 'ids' must NOT be in include; it's returned regardless
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"]  # no 'ids' here
    )
    ids = res.get("ids", [[]])[0]  # Chroma returns ids even if not requested in 'include'
    docs, n = [], len(res["documents"][0])
    for i in range(n):
        docs.append({
            "id": ids[i] if i < len(ids) else None,
            "text": res["documents"][0][i],
            "meta": res["metadatas"][0][i],
            "score": res["distances"][0][i],  # smaller is closer
        })
    return docs

# ---------- 5) Build the ChatGroq context (with cap) ----------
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

# ---------- 6) Ask ChatGroq (correct usage) ----------
def ask_chatgroq(query: str, context: str) -> str:
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    client = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model=model, temperature=0.2)

    messages = [
        SystemMessage(content=context),
        HumanMessage(content=query),
    ]
    ai = client.invoke(messages)
    # The LangChain Chat model returns an AIMessage
    return getattr(ai, "content", "").strip()

# ---------- 7) Glue it together ----------
def rag_answer(query: str, collection, k: int = 5) -> str:
    top = retrieve(query, collection, k=k)
    ctx = build_context(top)
    if safe_getenv_bool("DEBUG", False):
        with open("prompt.txt", "w", encoding="utf-8") as f:
            f.write(ctx)
    return ask_chatgroq(query, ctx)

# ---------- 8) Example usage ----------
if __name__ == "__main__":
    col = get_collection(persist_dir="./chroma_db", collection_name="my_docs")

    path = "samplepdf.pdf"   # or "YOUR_FILE.docx"
    if os.path.exists(path):
        stats = index_file(path, col, batch_size=128)
        print(f"Indexed {stats['count']} chunks from {stats['source']} (base_id={stats['base_id']})")

    question = "Explain what are Key Features mention regaring Food Image Calorie Estimation project in this document"
    print("\nQ:", question)
    print("\nA:", rag_answer(question, col, k=5))
