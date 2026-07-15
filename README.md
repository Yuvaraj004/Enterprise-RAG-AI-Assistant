# 📚 Enterprise RAG AI Assistant

An **Enterprise Retrieval-Augmented Generation (RAG) AI Assistant** built using **Python, LangChain, FAISS, Hugging Face Sentence Transformers, Google Gemini LLM, and Streamlit**. The assistant enables users to ask natural language questions over enterprise PDF documents and generates context-aware answers with document citations.

---

## 🚀 Features

- 📄 Multi-document PDF ingestion
- 📑 Automatic document chunking
- 🧠 Semantic search using Sentence Transformers
- ⚡ High-speed vector search using FAISS
- 🤖 Context-aware answer generation with Google Gemini
- 📌 Source citations (Document Name, Department, Page Number)
- 💾 Persistent FAISS index (No need to rebuild every run)
- 🏢 Enterprise document organization (HR, Finance, IT, Legal, etc.)
- 🧩 Modular architecture for scalability
- 🔍 Similarity score for retrieved chunks

---

# 🏗️ System Architecture

```
                    Enterprise RAG AI Assistant

                     PDF Documents
                           │
                           ▼
                  Document Manager
                           │
                           ▼
                     PDF Loader
                           │
                           ▼
                    Text Chunking
                           │
                           ▼
                 Metadata Generation
                           │
                           ▼
                Embedding Generator
            (Sentence Transformers)
                           │
                           ▼
                  FAISS Vector Store
                           │
                  ┌────────┴────────┐
                  │                 │
                  ▼                 ▼
            Index Manager      Retriever
                  │                 │
                  └────────┬────────┘
                           ▼
                    Prompt Builder
                           │
                           ▼
                     Gemini LLM
                           │
                           ▼
               Answer + Source Citation
```

---

# 📂 Project Structure

```
Enterprise-RAG-AI-Assistant/

│
├── app.py
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── documents/
│
├── indexes/
│   ├── faiss.index
│   └── metadata.pkl
│
└── src/
    ├── __init__.py
    ├── pdf_loader.py
    ├── document_manager.py
    ├── chunker.py
    ├── indexer.py
    ├── embedding.py
    ├── vector_store.py
    ├── retriever.py
    ├── prompt.py
    ├── llm.py
    ├── index_manager.py
    └── pipeline.py
```

---

# ⚙️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core Programming Language |
| LangChain | Text Chunking & Gemini Integration |
| PyMuPDF (fitz) | PDF Text Extraction |
| Sentence Transformers | Semantic Embeddings |
| FAISS | Vector Database |
| Google Gemini | Large Language Model |
| NumPy | Numerical Computation |
| Pickle | Persistent Metadata Storage |
| Streamlit | User Interface (Optional) |

---

# 🔄 Workflow

```
PDF Documents
      │
      ▼
Document Manager
      │
      ▼
PDF Loader
      │
      ▼
Extract Text
      │
      ▼
Recursive Chunking
      │
      ▼
Generate Embeddings
      │
      ▼
Store in FAISS
      │
      ▼
User Question
      │
      ▼
Generate Question Embedding
      │
      ▼
Retrieve Similar Chunks
      │
      ▼
Build Prompt
      │
      ▼
Gemini LLM
      │
      ▼
Answer + Source Citation
```

---

# 🧠 RAG Pipeline

### 1. Retrieval

- User question is converted into an embedding.
- FAISS retrieves the most relevant document chunks.

### 2. Augmentation

- Retrieved chunks are combined with the user's question.
- A structured prompt is created.

### 3. Generation

- The augmented prompt is sent to Gemini.
- Gemini generates a grounded response using only the retrieved context.

---

# 📊 Metadata Stored

Each chunk contains:

```python
{
    "text": "...",
    "document": "Employee_Handbook.pdf",
    "department": "HR",
    "page": 12,
    "chunk_id": 4,
    "score": 0.94
}
```

---

# 💡 Example Questions

```
How many annual leave days do employees receive?

What is the travel reimbursement policy?

What is the password policy?

What does the GDPR policy state?

How often are performance reviews conducted?

Can employees work remotely?
```

---

# 📈 Enterprise Features

- Multi-document Retrieval
- Metadata-based Retrieval
- Page-wise Document Processing
- Persistent Vector Database
- Semantic Search
- Similarity Scoring
- Modular Architecture
- Context-aware Prompting
- Source Citation
- Enterprise Folder Organization

---

# 🛠️ Installation

## Clone Repository

```bash
git clone https://github.com/Yuvaraj004/Enterprise-RAG-AI-Assistant.git

cd Enterprise-RAG-AI-Assistant
```

## Create Virtual Environment

```bash
python -m venv venv
```

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Configure API Key

Create a `.env` file.

```env
GOOGLE_API_KEY=YOUR_API_KEY
```

---

# ▶️ Run the Project

```bash
python app.py
```

---

# Sample Output

```
You:
How many annual leave days do employees receive?

AI:

Employees receive 18 annual leave days per calendar year.
Leave requests should be submitted at least five working days in advance.

Source:

Employee_Handbook.pdf
Department: HR
Page: 12
Similarity Score: 0.94
```

---

# 🎯 Skills Demonstrated

- Retrieval-Augmented Generation (RAG)
- Large Language Models (LLMs)
- Semantic Search
- Vector Databases
- Prompt Engineering
- Enterprise Search Systems
- Information Retrieval
- Natural Language Processing (NLP)
- Software Architecture
- Modular Python Development

---

# 🚀 Future Enhancements

- Streamlit Chat UI
- Hybrid Search (BM25 + FAISS)
- Conversation Memory
- Incremental Indexing
- FastAPI REST API
- Docker Deployment
- User Authentication
- Role-Based Access Control
- Analytics Dashboard
- Cloud Deployment (AWS / Azure / GCP)

---

# 👨‍💻 Author

**Yuvarajan G**

M.Sc. Data Science – VIT Vellore

- GitHub: https://github.com/Yuvaraj004
- LinkedIn: *(Add your LinkedIn profile here)*

---

# ⭐ If you found this project useful, consider giving it a star!
