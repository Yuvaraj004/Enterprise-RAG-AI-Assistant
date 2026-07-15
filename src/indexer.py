from src.chunker import TextChunker


class DocumentIndexer:

    def __init__(self):

        self.chunker = TextChunker()

    def create_chunks(self, documents):

        all_chunks = []

        for document in documents:

            # Loop through every page
            for page in document["pages"]:

                chunks = self.chunker.split_text(
                    page["text"]
                )

                for chunk_id, chunk in enumerate(chunks):

                    all_chunks.append(
                        {
                            "text": chunk,
                            "document": document["file_name"],
                            "department": document["department"],
                            "path": document["path"],
                            "page": page["page"],
                            "chunk_id": chunk_id
                        }
                    )

        return all_chunks