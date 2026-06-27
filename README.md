# 🚀 RAG System with LangChain and FastAPI 🌐

Welcome to this repository! This project demonstrates how to build a powerful Retrieval-Augmented Generation (RAG) system using **LangChain**, **Google Gemini**, and **FastAPI** for generating contextually relevant and accurate responses based on custom document data.

## 📋 Project Overview

The RAG system combines document retrieval and generative AI to provide smart, context-aware answers. Using **LangChain** for document splitting and vector embeddings (FAISS), **Google Gemini** for generation, and **FastAPI** for serving an API endpoint:

- 🗂️ **Document Loading**: Loads data from text files (`data/my_document.txt`).
- ✂️ **Text Splitting**: Breaks documents into manageable chunks.
- 🧠 **Embeddings & Vector Store**: Generates vector embeddings using Google Generative AI and stores them in FAISS.
- 🔍 **Retrieval**: Retrieves the most relevant document chunks based on user queries.
- 💬 **Generative Response**: Generates responses using Google Gemini (`gemini-1.5-flash`).
- 🌐 **FastAPI**: Exposes a `/query/` API endpoint for easy interaction.

## ⚙️ Setup and Installation

### Prerequisites

- 🐍 Python 3.10+
- 🔑 Free Google Gemini API Key (from [Google AI Studio](https://aistudio.google.com/))

### Installation Steps

1. **Set up a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your environment variables**:
   Create a `.env` file in the root directory and add your free Google Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_free_api_key_here
   ```

4. **Run the FastAPI server**:
   ```bash
   uvicorn main:app --reload
   ```
   Your FastAPI app will be running at `http://127.0.0.1:8000`. You can test the query endpoint at `http://127.0.0.1:8000/query/?query=your_question_here`.

---

## 🐳 Docker Setup (Optional)

If you prefer using Docker, you can run the application with a single command without installing Python locally:

```bash
docker compose up --build
```
This will build the image and start the FastAPI server at `http://127.0.0.1:8000`.
