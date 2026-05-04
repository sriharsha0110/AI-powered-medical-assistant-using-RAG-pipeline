# 🏥 LifeLineAI — AI-Powered Medical Assistant

A RAG (Retrieval Augmented Generation) based medical assistant that answers clinical questions with precise, grounded, single-line responses — without hallucinating.

## 💡 Problem Statement

General-purpose LLMs often hallucinate when answering medical questions — generating confident but incorrect information. LifeLineAI solves this by grounding every answer in a trusted medical knowledge base, ensuring responses are accurate and verifiable.

## 🏗️ Architecture

User Question
↓
Embed question using sentence-transformers
↓
Search ChromaDB for top 3 relevant medical chunks
↓
Build prompt with retrieved context
↓
Send to LLaMA 3.3 70B via Groq API
↓
Return precise, grounded medical answer

## 🛠️ Tech Stack

| Layer            | Technology                             | Why                                     |
|------------------|----------------------------------------|-----------------------------------------|
| API Framework    | FastAPI                                | Fast, modern, auto-generates docs       |
| Embedding Model  | sentence-transformers/all-MiniLM-L6-v2 | Free, runs locally, high quality        |
| Vector Database  | ChromaDB                               | Local, no setup, persistent storage     |
| LLM              | LLaMA 3.3 70B via Groq                 | Free tier, extremely fast LPU inference |
| Orchestration    | LangChain                              | Connects embedding, retrieval, and LLM  |

## 🔑 Key Technical Decisions

**Why RAG over direct LLM querying?**
LLMs answer from training data which can be outdated or hallucinated. RAG grounds answers in trusted documents — critical for medical use cases where wrong information causes harm.

**Why ChromaDB over Pinecone?**
ChromaDB runs locally with zero configuration. For a development and demo environment, this eliminates dependency on external services and keeps costs at zero.

**Why Groq over OpenAI/Gemini?**
Groq's LPU hardware delivers significantly faster inference than GPU-based alternatives. Combined with a generous free tier, it was the most practical choice for rapid development.

**Why sentence-transformers over OpenAI embeddings?**
The all-MiniLM-L6-v2 model runs locally, requires no API key, and produces high quality 384-dimensional embeddings suitable for semantic search.

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Groq API key (free at https://console.groq.com)

### Installation

```bash
git clone https://github.com/sriharsha0110/AI-powered-medical-assistant-using-RAG-pipeline.git
cd AI-powered-medical-assistant-using-RAG-pipeline
python -m venv venv
venv\Scripts\activate
pip install langchain langchain-groq langchain-huggingface langchain-community langchain-text-splitters chromadb sentence-transformers fastapi uvicorn python-dotenv
```

### Configuration
Create a `.env` file:
GROQ_API_KEY=your_groq_api_key_here

### Run

```bash
# Step 1 — Build the knowledge base
python ingest.py

# Step 2 — Start the API server
uvicorn main:app --reload
```

### Test
Open **http://127.0.0.1:8000/docs** and try:
```json
{
  "question": "What are the symptoms of dengue?"
}
```

---

## 📁 Project Structure
LifeLineAI/
├── data/
│   └── medical.txt       # Medical knowledge base
├── ingest.py             # Loads, chunks, embeds, stores documents
├── main.py               # FastAPI server with RAG pipeline
├── .gitignore
└── README.md

---

## 🔮 Future Improvements

- Add LangGraph for agentic routing — let LLM decide between ChromaDB and web search
- Expand knowledge base with WHO guidelines and medical journals
- Add conversation memory for multi-turn medical consultations
- Implement RAGAS evaluation for answer quality monitoring
- Build a frontend UI for patient-facing interactions

---

## 👨‍💻 Author

**Vanga Sriharsha**
- LinkedIn: https://www.linkedin.com/in/sriharsha-vanga0110
- GitHub: https://github.com/sriharsha0110