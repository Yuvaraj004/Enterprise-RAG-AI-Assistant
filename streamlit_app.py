import os
import pandas as pd
from pathlib import Path
import streamlit as st
from src.pipeline import RAGPipeline

# Page configuration
st.set_page_config(
    page_title="Enterprise RAG AI Assistant",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS
st.markdown("""
    <style>
    /* Dark glassmorphic headers and containers */
    .main-header {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C5CE7, #a29bfe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #A0AEC0;
        margin-bottom: 2rem;
    }
    /* Citation badges styling */
    .citation-badge {
        display: inline-block;
        background: rgba(108, 92, 231, 0.15);
        color: #a29bfe;
        border: 1px solid rgba(108, 92, 231, 0.3);
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 4px;
        transition: all 0.3s ease;
    }
    .citation-badge:hover {
        background: rgba(108, 92, 231, 0.25);
        border-color: #6C5CE7;
        transform: translateY(-1px);
    }
    /* Stat cards */
    .stat-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        border-color: rgba(108, 92, 231, 0.4);
    }
    .stat-val {
        font-size: 2.2rem;
        font-weight: 700;
        color: #6C5CE7;
        margin-bottom: 0.2rem;
    }
    .stat-label {
        font-size: 0.9rem;
        color: #A0AEC0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize RAG Pipeline and cache it
@st.cache_resource
def get_pipeline():
    pipeline = RAGPipeline()
    pipeline.initialize()
    return pipeline

try:
    pipeline = get_pipeline()
except Exception as e:
    st.error(f"Error initializing RAG Pipeline: {e}")
    st.stop()

# Helper to scan available departments
def get_available_departments():
    doc_dir = Path("documents")
    depts = ["documents"]  # Root directory
    if doc_dir.exists():
        for item in doc_dir.iterdir():
            if item.is_dir() and not item.name.startswith("."):
                depts.append(item.name)
    return depts

# Helper to scan indexed documents
def get_indexed_documents_list():
    if not pipeline.vector_db or not pipeline.vector_db.metadata:
        return []
    return sorted(list(set(m["document"] for m in pipeline.vector_db.metadata)))

# Initialize Session States
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar Controls
st.sidebar.markdown("<h2 style='text-align: center; color: #6C5CE7;'>⚙️ RAG Controls</h2>", unsafe_allow_html=True)

# File Uploader
st.sidebar.markdown("---")
st.sidebar.markdown("### 📤 Upload New Document")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")
available_depts = get_available_departments()
target_dept = st.sidebar.selectbox("Select Target Department", available_depts)
custom_dept = st.sidebar.text_input("Or create custom department:")

if st.sidebar.button("Upload & Index", use_container_width=True):
    if uploaded_file is not None:
        dept = custom_dept.strip() if custom_dept.strip() else target_dept
        dest_folder = Path("documents") if dept == "documents" else Path("documents") / dept
        dest_folder.mkdir(parents=True, exist_ok=True)
        
        file_path = dest_folder / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        with st.sidebar.spinner("Incrementally indexing document..."):
            pipeline.initialize()  # Incremental update triggered
            
        st.sidebar.success(f"Uploaded and indexed '{uploaded_file.name}' under department '{dept}'!")
        st.rerun()
    else:
        st.sidebar.warning("Please select a PDF file to upload.")

# Filters
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Search Filters")
selected_departments = st.sidebar.multiselect(
    "Filter by Department",
    options=get_available_departments()
)
selected_documents = st.sidebar.multiselect(
    "Filter by Document",
    options=get_indexed_documents_list()
)

# Expand window slider
expand_window = st.sidebar.slider(
    "Context Expansion Window (adjacent chunks)",
    min_value=0,
    max_value=3,
    value=1,
    help="Determines the number of adjacent chunks retrieved to expand context."
)

if st.sidebar.button("Clear Chat Memory", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# Main Application Layout
st.markdown("<h1 class='main-header'>Enterprise RAG AI Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Powered by Gemini 3.1 Flash-Lite & Hybrid Search (BM25 + FAISS)</p>", unsafe_allow_html=True)

# Tabs
tab_chat, tab_dashboard = st.tabs(["💬 Assistant Chat", "📊 Analytics Dashboard"])

# TAB 1: Chat Assistant
with tab_chat:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            # Display source citations if present
            if message.get("sources"):
                st.markdown("<p style='font-size: 0.85rem; color:#A0AEC0; margin-top:0.8rem; font-weight:600;'>Sources Cited:</p>", unsafe_allow_html=True)
                for src in message["sources"]:
                    st.markdown(
                        f"<span class='citation-badge'>📄 {src['document']} (Page {src['page']}) [Score: {src['score']}]</span>",
                        unsafe_allow_html=True
                    )

    # Question Input
    if question := st.chat_input("Ask a question about the indexed enterprise documents..."):
        # Add user message to display
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Run query through RAG pipeline
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            with st.spinner("Analyzing context & generating response..."):
                answer, sources = pipeline.ask(
                    question=question,
                    chat_history=st.session_state.messages[:-1],  # Exclude current question to avoid duplicates
                    department_filter=selected_departments if selected_departments else None,
                    document_filter=selected_documents if selected_documents else None,
                    expand_window=expand_window
                )
            
            message_placeholder.markdown(answer)
            
            # Display citation badges below the response
            if sources:
                st.markdown("<p style='font-size: 0.85rem; color:#A0AEC0; margin-top:0.8rem; font-weight:600;'>Sources Cited:</p>", unsafe_allow_html=True)
                for src in sources:
                    st.markdown(
                        f"<span class='citation-badge'>📄 {src['document']} (Page {src['page']}) [Score: {src['score']}]</span>",
                        unsafe_allow_html=True
                    )
            
            # Save assistant message
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

# TAB 2: Dashboard & Analytics
with tab_dashboard:
    metadata = pipeline.vector_db.metadata if (pipeline.vector_db and pipeline.vector_db.metadata) else []
    total_chunks = len(metadata)
    total_docs = len(set(m["document"] for m in metadata)) if metadata else 0
    total_depts = len(set(m["department"] for m in metadata)) if metadata else 0
    
    # Header stats cards
    col_1, col_2, col_3 = st.columns(3)
    with col_1:
        st.markdown(
            f"<div class='stat-card'><div class='stat-val'>{total_docs}</div><div class='stat-label'>Indexed Documents</div></div>",
            unsafe_allow_html=True
        )
    with col_2:
        st.markdown(
            f"<div class='stat-card'><div class='stat-val'>{total_chunks}</div><div class='stat-label'>Total Text Chunks</div></div>",
            unsafe_allow_html=True
        )
    with col_3:
        st.markdown(
            f"<div class='stat-card'><div class='stat-val'>{total_depts}</div><div class='stat-label'>Active Departments</div></div>",
            unsafe_allow_html=True
        )
        
    st.markdown("### Chunks Distribution by Department")
    if metadata:
        dept_counts = {}
        for m in metadata:
            dept = m.get("department", "documents")
            dept_counts[dept] = dept_counts.get(dept, 0) + 1
        
        df_dept = pd.DataFrame(list(dept_counts.items()), columns=["Department", "Chunk Count"])
        st.bar_chart(df_dept.set_index("Department"))
        
        # Details list table
        st.markdown("### Document Details")
        doc_details = {}
        for m in metadata:
            doc = m["document"]
            if doc not in doc_details:
                doc_details[doc] = {
                    "Document Name": doc,
                    "Department": m.get("department", "documents"),
                    "Total Chunks": 0,
                    "Total Pages": set()
                }
            doc_details[doc]["Total Chunks"] += 1
            doc_details[doc]["Total Pages"].add(m.get("page", 1))
            
        table_data = []
        for details in doc_details.values():
            table_data.append({
                "Document Name": details["Document Name"],
                "Department": details["Department"],
                "Total Chunks": details["Total Chunks"],
                "Total Pages": len(details["Total Pages"])
            })
            
        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True)
    else:
        st.info("No documents have been indexed yet. Upload a PDF from the sidebar to begin!")
