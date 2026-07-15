import faiss
import numpy as np


class VectorStore:

    def __init__(self, embedding_dimension):
        self.index = faiss.IndexFlatL2(embedding_dimension)
        self.metadata = []

    def load_existing(self, index, metadata):
        self.index = index
        self.metadata = metadata

    def add_embeddings(self, embeddings, chunks):
        embeddings = np.array(embeddings).astype("float32")

        self.index.add(embeddings)
        self.metadata.extend(chunks)

    def search(self, query_embedding, k=3):

        query_embedding = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_embedding, k)

        results = []

        for distance, idx in zip(distances[0], indices[0]):

            if idx == -1:
                continue

            result = self.metadata[idx].copy()

            # Convert L2 distance into a simple similarity score
            similarity = 1 / (1 + float(distance))

            result["score"] = round(similarity, 4)

            results.append(result)

        return results