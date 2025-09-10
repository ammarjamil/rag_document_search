# 📄 RAG Uploader (FastAPI + ChromaDB + Groq LLM)

A simple Retrieval-Augmented Generation (RAG) web app built with **FastAPI**, **ChromaDB**, and **Groq LLM**.  
It lets you upload a PDF or Word document, indexes it into a vector database, and then answers your questions based on the document’s content.

---

## 🚀 Features
- Upload **PDF** or **Word (.docx)** files.
- Extracts and **chunks** document text (paragraph-aware with overlap).
- Stores embeddings in a **persistent ChromaDB** collection (`./chroma_db`).
- Retrieves top chunks with **MiniLM embeddings**.
- Sends the grounded context to **Groq’s LLM** for accurate answers.
- Minimal **FastAPI + HTML UI** with:
  - Styled upload form
  - Rich **Answer Card** (copy, download, expand/collapse, provenance info)

---

## 🛠️ Tech Stack
- [FastAPI](https://fastapi.tiangolo.com/) — web framework
- [Uvicorn](https://www.uvicorn.org/) — ASGI server
- [pypdf](https://pypi.org/project/pypdf/) & [python-docx](https://pypi.org/project/python-docx/) — document loaders
- [ChromaDB](https://www.trychroma.com/) — vector database
- [sentence-transformers](https://www.sbert.net/) — embeddings (`all-MiniLM-L6-v2`)
- [LangChain](https://www.langchain.com/) + [langchain-groq](https://pypi.org/project/langchain-groq/) — Groq LLM integration

---

## 📂 Project Structure
```
.
├── app.py             # Main FastAPI app
├── requirements.txt   # Python dependencies
├── .gitignore         # Ignore env, cache, uploads, vector DB
├── uploads/           # Uploaded files (ignored in git)
├── chroma_db/         # Persistent ChromaDB data (ignored in git)
└── .env               # API keys and config (ignored in git)
```

---

## ⚙️ Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/rag-uploader.git
cd rag-uploader
```

### 2. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment
Create a `.env` file:
```ini
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=llama-3.1-70b-versatile
DEBUG=true
```

### 5. Run the server
```bash
uvicorn app:app --reload
```

App will be live at: [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 📘 Usage
1. Open the app in your browser.
2. Upload a `.pdf` or `.docx` file.
3. Type your question (e.g. *"What are the key features of this project?"*).
4. Get an **LLM-grounded answer** with provenance and actions (copy, download, expand).

---

## 🔒 Security Notes
- `.env`, `uploads/`, and `chroma_db/` are ignored in git.
- CORS is currently `allow_origins=["*"]`. Change this for production.
- Consider max file size checks for uploads.

---

## 🛠️ Development
- Debug prompts and responses are saved in `prompt.txt` and `response.txt` when `DEBUG=true`.
- Code is fully self-contained — no front-end build system needed.

---

## 📜 License
MIT License © 2025 Your Name
