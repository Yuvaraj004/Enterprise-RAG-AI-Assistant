from pathlib import Path
from src.document_manager import DocumentManager
from src.indexer import DocumentIndexer
from src.embedding import EmbeddingGenerator
from src.vector_store import VectorStore
from src.index_manager import IndexManager
from src.retriever import Retriever
from src.prompt import PromptBuilder
from src.llm import GeminiLLM


class RAGPipeline:

    def __init__(self):
        self.embedding_model = EmbeddingGenerator()
        self.index_manager = IndexManager()
        self.prompt_builder = PromptBuilder()
        self.llm = GeminiLLM()
        self.vector_db = None
        self.retriever = None

    def initialize(self):
        """
        Initializes the RAG Pipeline.
        Supports Incremental Indexing: checks if files have been added or deleted,
        and dynamically updates the FAISS index and metadata without rebuilds unless necessary.
        """
        all_pdf_files = list(Path("documents").rglob("*.pdf"))
        loaded = self.index_manager.load()

        if loaded:
            print("Loading Existing Index...")
            index, metadata = loaded
            
            # Map existing file paths
            existing_paths = {m["path"] for m in metadata}
            current_paths = {str(pdf) for pdf in all_pdf_files}
            
            # Identify changes
            new_files = [pdf for pdf in all_pdf_files if str(pdf) not in existing_paths]
            deleted_paths = existing_paths - current_paths
            
            if deleted_paths:
                print(f"Detected {len(deleted_paths)} deleted files. Rebuilding index...")
                self._rebuild_index_from_scratch(all_pdf_files)
            elif new_files:
                print(f"Detected {len(new_files)} new files. Indexing incrementally...")
                self.vector_db = VectorStore(index.d)
                self.vector_db.load_existing(index, metadata)
                
                # Index only new documents
                manager = DocumentManager()
                new_docs = manager.load_documents(new_files)
                
                indexer = DocumentIndexer()
                new_chunks = indexer.create_chunks(new_docs)
                
                if new_chunks:
                    print(f"Created {len(new_chunks)} new chunks")
                    new_texts = [chunk["text"] for chunk in new_chunks]
                    new_embeddings = self.embedding_model.generate_embeddings(new_texts)
                    
                    self.vector_db.add_embeddings(new_embeddings, new_chunks)
                    self.index_manager.save(self.vector_db)
                else:
                    print("No new chunks extracted from new files.")
            else:
                print(f"No changes detected. Loaded existing index with {len(metadata)} chunks.")
                self.vector_db = VectorStore(index.d)
                self.vector_db.load_existing(index, metadata)
        else:
            print("No existing index found. Building index from scratch...")
            self._rebuild_index_from_scratch(all_pdf_files)

        # Setup Retriever with Vector Database
        self.retriever = Retriever(self.vector_db)

    def _rebuild_index_from_scratch(self, pdf_files):
        """Rebuilds the FAISS index and metadata pickle file from scratch for the given files."""
        manager = DocumentManager()
        documents = manager.load_documents(pdf_files)
        print(f"Loaded {len(documents)} documents")

        indexer = DocumentIndexer()
        chunks = indexer.create_chunks(documents)
        print(f"Created {len(chunks)} chunks")

        if chunks:
            texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.generate_embeddings(texts)

            self.vector_db = VectorStore(embeddings.shape[1])
            self.vector_db.add_embeddings(embeddings, chunks)
            self.index_manager.save(self.vector_db)
        else:
            # Fallback to an empty VectorStore with 384 dimensions (all-MiniLM-L6-v2 size)
            self.vector_db = VectorStore(384)
            self.index_manager.save(self.vector_db)
            print("No documents to index.")

    def ask(self, question, chat_history=None, department_filter=None, document_filter=None, expand_window=1):
        """
        Retrieves matching chunks, builds the prompt (incorporating filters and history),
        and generates the AI answer.
        """
        if not self.retriever:
            return "Retriever is not initialized. Please run initialize() first.", []

        # Retrieve results using hybrid search & filters
        results = self.retriever.retrieve(
            question,
            k=3,
            department_filter=department_filter,
            document_filter=document_filter
        )

        # Apply Context Expansion to build RAG context
        context = self.retriever.get_context_from_results(results, window=expand_window)

        # Build prompt with history
        prompt = self.prompt_builder.build(
            context,
            question,
            chat_history=chat_history
        )

        # Invoke Gemini LLM
        answer_content = self.llm.llm.invoke(prompt).content

        if isinstance(answer_content, list):
            text_parts = []
            for block in answer_content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif isinstance(block, str):
                    text_parts.append(block)
            answer = "".join(text_parts)
        else:
            answer = str(answer_content)

        return answer, results