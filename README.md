# High-Precision Document QA Agent 🚀

A premium, high-performance RAG (Retrieval-Augmented Generation) pipeline designed for competitive benchmarking and enterprise-grade reliability. This agent features an advanced confidence signaling system and optimized document processing layers.

---

## 🏗️ Architecture & Core Engine

This system is built for **Latency-First High-Precision QA**. It minimizes network overhead and maximizes grounding accuracy through a multi-stage pipeline:

1.  **Ingestion & Processing**: Parallel processing of PDF, DOCX, TXT, CSV, and Images (OCR via Tesseract).
2.  **Vector Search**: FAISS-backed retrieval using `Sentence-Transformers (all-MiniLM-L6-v2)`.
3.  **Reliability Modeling**: A proprietary confidence engine that evaluates every response using:
    -   **Entropy/Agreement**: Cross-referencing multiple reasoning paths.
    -   **Contradiction Detection**: Numerical and semantic consistency checks.
    -   **Citation Matching**: Direct verification of claims against retrieved context.
4.  **Inference Layer**: Powering sub-second responses using **Groq (Llama-3.3-70B)**.

---

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python 3.9+)
- **Storage**: FAISS (Vector Store with disk persistence)
- **Embeddings**: Sentence-Transformers
- **Processing**: PyMuPDF (PDF), Pytesseract (OCR), LangChain Splitters
- **Frontend**: React + Vite (Glassmorphism Modern UI)
- **Monitoring**: Integrated Latency Benchmarking

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9 or higher
- Node.js & npm (for modern frontend)
- Tesseract OCR (optional, for image processing)

### 2. Backend Setup
1. Clone the repository and navigate to the folder.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure `.env` file with your `mercury key`.
5. Start the FastAPI server:
   ```bash
   python app.py
   ```

### 3. Frontend Setup
1. Open a new terminal and navigate to the frontend directory:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
2. Open `http://localhost:5173` in your browser.

---

## 🖥️ Alternative Interfaces

The system includes multiple ways to interact with the QA engine:

### 📟 Interactive CLI (`terminal_chat.py`)
A fast-access terminal interface for direct Q&A and folder ingestion.
- **Run**: `python terminal_chat.py`
- **Commands**: `/upload <path>`, `/status`, `/clear`, `/exit`

### 🎨 Streamlit Interface (`streamlit_app.py`)
A lightweight, data-focused UI for rapid testing.
- **Run**: `streamlit run streamlit_app.py`

---

## 📊 Performance & Benchmarking

The project contains a built-in benchmarking tool to track latency and confidence metrics.
- **Run**: `python benchmark.py`
- **Generates**: Reports on average backend latency, retrieval speed, inference time, and reliability confidence.

---

## ✨ Features
- **Deterministic Prompting**: Strictly follows retrieval context to avoid hallucinations.
- **Advanced Confidence Engine**: Real-time reliability scoring (0.0 to 1.0).
- **Fast PDF Ingestion**: Disk-cached PDF parsing using PyMuPDF.
- **OCR Support**: Built-in support for image documents.
- **Modern UI**: Dark mode, glassmorphism, and smooth micro-animations.

---


