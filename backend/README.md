# 📄 PDF RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload any PDF and chat with it using OpenAI's GPT-4o-mini. Built with LangChain, FAISS, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![LangChain](https://img.shields.io/badge/LangChain-0.x-green?style=flat-square)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-purple?style=flat-square&logo=openai)

---

## 🚀 Features

- 📤 Upload any PDF via sidebar
- 🔍 Semantic search using FAISS vector store
- 🤖 GPT-4o-mini powered answers grounded in your document
- 💬 Full chat history persisted across the session
- 🛡️ Hallucination-resistant — answers only from your document
- 🔐 Secure API key management via `.env`

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector Store | FAISS |
| Framework | LangChain |
| PDF Parsing | PyMuPDF |
| UI | Streamlit |
| Config | python-dotenv |

---

## 📁 Project Structure

```
pdf-rag-chatbot/
│
├── backend/
│   └── rag.py              # Core RAG pipeline
│
├── .env                    # API keys (never commit this)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a `.env` file in the root directory:

```env
OPENAI_API_KEY=sk-your-openai-api-key-here
```

> Get your API key from [platform.openai.com](https://platform.openai.com)

### 5. Run the app

```bash
streamlit run backend/rag.py
```

---

## 📦 Requirements

```txt
streamlit
langchain
langchain-openai
langchain-community
langchain-text-splitters
langchain-core
faiss-cpu
pymupdf
python-dotenv
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 💡 How It Works

```
PDF Upload → Text Extraction (PyMuPDF)
         → Chunking (RecursiveCharacterTextSplitter)
         → Embeddings (text-embedding-3-small)
         → Vector Store (FAISS)
         → User Query → Similarity Search (k=5)
         → Context + Prompt → GPT-4o-mini
         → Answer displayed in chat
```

---

## 🔧 Configuration

You can tune these parameters in `rag.py` to improve retrieval quality:

```python
# Chunking
chunk_size = 500        # smaller = better for specific facts
chunk_overlap = 100     # overlap helps avoid missing context at boundaries

# Retrieval
k = 5                   # number of chunks retrieved per query
```

---

## 💰 Cost Estimate (OpenAI)

| Model | Price |
|---|---|
| `text-embedding-3-small` | $0.02 / 1M tokens |
| `gpt-4o-mini` input | $0.15 / 1M tokens |
| `gpt-4o-mini` output | $0.60 / 1M tokens |

> With $4 in OpenAI credits you can embed hundreds of PDFs and handle thousands of queries.

---

## 🙋 FAQ

**Q: The chatbot says "I don't know" for things clearly in my PDF.**
A: Try reducing `chunk_size` to `500` and increasing `k` to `5` for better retrieval.

**Q: Can I use a different LLM?**
A: Yes — swap `ChatOpenAI` with any LangChain-supported LLM like Cohere, Anthropic, or a local Ollama model.

**Q: Is my PDF data sent to OpenAI?**
A: Yes — chunks of your PDF text are sent to OpenAI's API for embedding and answering. Do not upload sensitive/confidential documents.

---

## 📜 License

MIT License — feel free to use, modify, and distribute.

---

## 🤝 Connect

Made with ❤️ by **[Your Name](https://linkedin.com/in/your-profile)**

⭐ Star this repo if you found it helpful!
