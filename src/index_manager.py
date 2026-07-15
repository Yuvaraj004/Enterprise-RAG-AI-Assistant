import faiss
import pickle
import os


class IndexManager:

    def save(self, vector_db):

        os.makedirs("indexes", exist_ok=True)

        faiss.write_index(
            vector_db.index,
            "indexes/faiss.index"
        )

        with open(
            "indexes/metadata.pkl",
            "wb"
        ) as f:

            pickle.dump(
                vector_db.metadata,
                f
            )

    def load(self):

        if not os.path.exists(
            "indexes/faiss.index"
        ):

            return None

        index = faiss.read_index(
            "indexes/faiss.index"
        )

        with open(
            "indexes/metadata.pkl",
            "rb"
        ) as f:

            metadata = pickle.load(f)

        return index, metadata