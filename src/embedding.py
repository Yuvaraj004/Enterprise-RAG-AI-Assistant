from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:

    def __init__(self,
                 model_name="all-MiniLM-L6-v2"):

        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name)

        print("Model loaded successfully!")

    def generate_embeddings(self, chunks):

        embeddings = self.model.encode(
            chunks,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings