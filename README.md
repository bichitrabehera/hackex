# 📄 PDF Question Answering API  
(FastAPI + Pinecone + Google Gemini)

This project is an **LLM-powered Question Answering API** that processes **PDF documents** from a given URL and answers user queries based on the document content.

---

## 🚀 Overview
- **Input:** A remote PDF URL and a natural language question.
- **Process:**
  1. Downloads and extracts text from the provided PDF.
  2. Splits the text into chunks and generates vector embeddings.
  3. Stores and retrieves these embeddings from **Pinecone**.
  4. Fetches the most relevant context to the query.
  5. Passes context and question to **Google Gemini API** to generate the answer.
- **Output:** A precise, context-aware answer.

---

## 📦 Tech Stack
- **FastAPI** – REST API framework
- **Pinecone** – Vector database for storing embeddings
- **Google Gemini API** – Large Language Model for answering questions
- **PDF Parsing** – `pdfplumber` / `PyPDF2` for text extraction

---

## 🛠 How It Works

```text
PDF URL
↓
[PDF Downloader]
↓
[PDF Text Extractor]
↓
[Embeddings Generator]
↓
[Pinecone Vector Store]
↓
[Relevant Context Retrieval]
↓
[Google Gemini API]
↓
Answer
