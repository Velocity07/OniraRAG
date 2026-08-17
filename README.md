<div align="center">

<img src="cover.png" alt="OniraRAG Banner" width="100%" style="border-radius: 12px; margin-bottom: 20px;" />

# 🌌 OniraRAG
### Enterprise-Grade Cyclic Autonomous Knowledge Mesh & Hybrid RAG Engine

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg?logo=diagram-project&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Local%20Inference-Ollama-black.svg?logo=ollama&logoColor=white)](https://ollama.ai)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit%201.35%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Security](https://img.shields.io/badge/Security-Zero--Egress%20Air--Gapped-10b981.svg)](#-zero-egress-security)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <b>OniraRAG</b> is a fully local, self-correcting agentic retrieval system designed for high-precision technical intelligence. Built on a stateful <b>LangGraph</b> cycle, it merges <b>ChromaDB dense vectors</b> with <b>BM25 sparse lexical search</b>, runs local cross-encoder neural re-ranking via <b>FlashRank</b>, transcribes embedded PDF diagrams using <b>Moondream vision</b>, and dynamically falls back to live web search when local context is insufficient.
</p>

</div>

---

## 📑 Table of Contents
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Supported Formats](#-supported-file-formats)
- [Quick Start](#-quick-start)
  - [Windows (1-Click Launcher)](#windows-1-click-setup)
  - [Linux & macOS Manual Setup](#linux--macos-manual-setup)
- [Workstation Telemetry & Tabs](#-workstation-telemetry--tabs)
- [Directory Structure](#-directory-structure)
- [Security & Zero-Egress Architecture](#-security--zero-egress-architecture)
- [License](#-license)

---

## ⚡ Key Features

- **Cyclic Agentic Orchestration (LangGraph):** Autonomous document grader validates context relevance. Ambiguous prompts trigger an automatic query rewriting loop; missing facts dynamically pivot to zero-cost live web search.
- **Hybrid Retrieval (Dense + Sparse):** Combines semantic vector similarity (`nomic-embed-text` via ChromaDB) with exact keyword matching (`BM25`) so specific function names, variables, and numerical codes are never missed.
- **Neural Re-Ranking (FlashRank):** Micro-cross-encoder (`ms-marco-TinyBERT-L-2-v2`) re-scores merged candidates locally, passing only the top-scoring passages to the LLM context window.
- **Multimodal Visual PDF Extraction:** PyMuPDF extracts embedded technical plots, flowcharts, and architecture diagrams, annotated locally by `moondream` vision model.
- **Token Streaming with Claude-Style Animations:** Real-time typewriter output powered by `qwen2.5:1.5b` with animated orbital shimmer indicators.
- **Persistent SQLite Engine:** Conversation threads, full decision telemetry traces, and vector audit queries persist across server reboots via `onirarag_history.db`.
- **Dynamic Chromatic UI:** Glassmorphic dashboard featuring 5 swappable themes (Aurora Cyber, Siltstone Earth, Neon Emerald, Cosmic Sunset, Mystic Nebula) and 1-click Markdown briefing export.

---

## 🕸️ System Architecture

```mermaid
flowchart TD
    Start([User Query]) --> Ingest[Hybrid Retrieval: ChromaDB Dense + BM25 Sparse]
    Ingest --> Rerank[Neural Re-Ranking: FlashRank TinyBERT]
    Rerank --> Grade{Node: Document Grader}
    Grade -- "Pass (Relevant)" --> Synth[Node: Real-Time Token Streaming]
    Grade -- "Fail (Irrelevant)" --> Router{Retry Count < 1?}
    Router -- "Yes" --> Rewrite[Node: Autonomous Query Optimizer]
    Rewrite --> Ingest
    Router -- "No" --> Web[Node: Live Web Search Fallback]
    Web --> Synth
    Synth --> Deliver([Deliver Grounded Output & Save to SQLite])

```

---

## 📂 Supported File Formats

| Format | Extension | Ingestion Pipeline | Extraction Capability |
| --- | --- | --- | --- |
| **PDF Documents** | `.pdf` | `PyMuPDF` + `Moondream Vision` | Extracts raw text + generates AI descriptions for charts & diagrams |
| **Word Files** | `.docx` | `Docx2txtLoader` | Parses headers, formatted body copy, and bulleted lists |
| **Spreadsheets** | `.csv`, `.xlsx`, `.xls` | `Pandas` + `CSVLoader` | Serializes tabular datasets, financial records, and catalog schemas |
| **Plain Text / Code** | `.txt`, `.md` | `TextLoader (UTF-8)` | Indexes technical documentation, markdown notes, and source files |

---

## 🚀 Quick Start

### Prerequisites

1. **Python 3.10+** installed and added to PATH.
2. **[Ollama](https://ollama.com/)** installed and running on your system.

---

### Windows (1-Click Setup)

1. Clone the repository:
```bash
git clone [https://github.com/Velocity07/OniraRAG.git](https://github.com/Velocity07/OniraRAG.git)
cd OniraRAG

```


2. Double-click **`run.bat`**.

> `run.bat` automatically configures the Python virtual environment, installs dependencies, pulls required Ollama weights (`qwen2.5:1.5b`, `nomic-embed-text`, `moondream`), and opens the interface at `http://localhost:8501`.

---

### Linux & macOS Manual Setup

```bash
# 1. Clone repository
git clone [https://github.com/Velocity07/OniraRAG.git](https://github.com/Velocity07/OniraRAG.git)
cd OniraRAG

# 2. Initialize and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install core dependencies
pip install -r requirements.txt

# 4. Pull local neural models via Ollama
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
ollama pull moondream

# 5. Launch the workstation
streamlit run app.py

```

---

## 🖥️ Workstation Telemetry & Tabs

* **Executive Intelligence Chat:** Main conversation viewport featuring isolated session history drawers, token typewriter streaming, and expandable trace cards detailing document grading scores and raw evidence passages.
* **Vector Index & Passage Explorer:** Direct query interface into raw ChromaDB embeddings with an audit trail, 1-click query re-runs, and search history cleanup.
* **Architecture Visualizer:** Interactive state machine graph illustrating the cyclic agent flow.

---

## 📁 Directory Structure

```text
OniraRAG/
├── app.py                  # Primary Streamlit enterprise dashboard & UI
├── agent.py                # LangGraph state machine, hybrid retrieval & nodes
├── multimodal_loader.py    # PyMuPDF visual parser & Moondream figure describer
├── database.py             # SQLite persistence layer for sessions & audit logs
├── run.bat                 # Automated 1-click Windows bootstrap & launcher
├── requirements.txt        # Production dependency specifications
├── cover.png               # Repository banner image
├── .gitignore              # Ignores databases, cached models, and uploads
└── README.md               # Project documentation

```

---

## 🛡️ Zero-Egress Security

OniraRAG is engineered with an air-gapped security model:

* **Local Vectors:** ChromaDB collections and BM25 indices remain on local disk (`./chroma_db`).
* **Local Inference:** LLM generation and embedding calculations run strictly on local GPU/CPU hardware via Ollama.
* **Controlled Egress:** Outbound internet calls occur exclusively through the web search fallback node when local documents do not contain the required facts.

---

## 📄 License

This project is distributed under the **MIT License**. See `LICENSE` for details.

```

