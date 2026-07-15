import re
from rank_bm25 import BM25Okapi
from src.embedding import EmbeddingGenerator

class Retriever:

    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.embedding_model = EmbeddingGenerator()
        self.bm25 = None
        self.update_bm25()

    def tokenize(self, text):
        # Clean and split into lowercased alphanumeric tokens
        return re.findall(r'\w+', text.lower())

    def update_bm25(self):
        """Re-initializes the BM25 index using the current metadata in vector_store."""
        if self.vector_store and self.vector_store.metadata:
            corpus = [self.tokenize(chunk["text"]) for chunk in self.vector_store.metadata]
            self.bm25 = BM25Okapi(corpus)
        else:
            self.bm25 = None

    def retrieve(self, question, k=3, department_filter=None, document_filter=None):
        """
        Retrieves matching chunks using Hybrid Search (BM25 + FAISS) with Reciprocal Rank Fusion (RRF).
        Supports metadata filtering by department and document.
        """
        if not self.vector_store or not self.vector_store.metadata:
            return []

        # 1. Filter candidates based on metadata filters
        candidates = []
        for idx, chunk in enumerate(self.vector_store.metadata):
            if department_filter:
                depts = [department_filter] if isinstance(department_filter, str) else department_filter
                if chunk.get("department") not in depts:
                    continue
            if document_filter:
                docs = [document_filter] if isinstance(document_filter, str) else document_filter
                if chunk.get("document") not in docs:
                    continue
            candidates.append(idx)

        if not candidates:
            return []

        # 2. Dense Search (FAISS)
        query_embedding = self.embedding_model.generate_embeddings([question])[0]
        # Retrieve a large number of candidates from FAISS for post-filtering
        search_k = min(len(self.vector_store.metadata), 200)
        distances, indices = self.vector_store.index.search(
            query_embedding.reshape(1, -1).astype("float32"), search_k
        )

        faiss_rank = {}
        faiss_scores = {}
        rank = 1
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            if idx in candidates:
                faiss_rank[idx] = rank
                # Calculate simple similarity score from L2 distance
                similarity = 1 / (1 + float(dist))
                faiss_scores[idx] = round(similarity, 4)
                rank += 1

        # 3. Sparse Search (BM25)
        bm25_rank = {}
        if self.bm25:
            tokenized_query = self.tokenize(question)
            bm25_scores = self.bm25.get_scores(tokenized_query)
            
            # Sort candidates by their BM25 score
            candidate_bm25 = [(idx, bm25_scores[idx]) for idx in candidates]
            candidate_bm25.sort(key=lambda x: x[1], reverse=True)
            
            rank = 1
            for idx, score in candidate_bm25:
                if score > 0:  # Only rank chunks that have some keyword overlap
                    bm25_rank[idx] = rank
                    rank += 1

        # 4. Reciprocal Rank Fusion (RRF)
        rrf_scores = []
        for idx in candidates:
            f_rank = faiss_rank.get(idx, 99999)
            b_rank = bm25_rank.get(idx, 99999)
            
            # RRF score formula (constant = 60)
            score = (1.0 / (60 + f_rank)) + (1.0 / (60 + b_rank))
            rrf_scores.append((idx, score))

        # Sort by RRF score descending
        rrf_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = rrf_scores[:k]

        # 5. Build final result list
        results = []
        for idx, rrf_score in top_candidates:
            result = self.vector_store.metadata[idx].copy()
            # If it had a FAISS score, use it; otherwise estimate similarity from RRF or keep default
            result["score"] = faiss_scores.get(idx, 0.5)
            result["rrf_score"] = round(rrf_score, 6)
            results.append(result)

        return results

    def get_context_from_results(self, results, window=1):
        """
        Builds a merged context string from RRF results, applying Context Expansion
        by retrieving adjacent chunks while preventing overlaps and duplicates.
        """
        if not results:
            return ""

        # Group matched chunks by document name and path
        grouped = {}
        for chunk in results:
            key = (chunk["document"], chunk["path"])
            grouped.setdefault(key, []).append(chunk)

        merged_contexts = []
        for (doc_name, doc_path), chunks in grouped.items():
            # Sort chunks by chunk_id to process them in order
            chunks.sort(key=lambda x: x["chunk_id"])

            # Find all unique chunk IDs we want to include (matched chunks + their neighbors)
            target_ids = set()
            for chunk in chunks:
                start_id = max(0, chunk["chunk_id"] - window)
                # Expand up to the maximum chunk_id in this document
                for cid in range(start_id, chunk["chunk_id"] + window + 1):
                    target_ids.add(cid)

            # Retrieve all chunks for this document that fall in target_ids
            doc_chunks = [
                other for other in self.vector_store.metadata
                if other["document"] == doc_name and other["path"] == doc_path and other["chunk_id"] in target_ids
            ]
            doc_chunks.sort(key=lambda x: x["chunk_id"])

            # Join the text of the contiguous chunks
            doc_text = f"--- Document: {doc_name} ---\n"
            doc_text += "\n".join([f"[Page {c['page']}] {c['text']}" for c in doc_chunks])
            merged_contexts.append(doc_text)

        return "\n\n".join(merged_contexts)