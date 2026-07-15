from pathlib import Path
from src.pdf_loader import PDFLoader

class DocumentManager:

    def load_documents(self, folder_or_files):
        """
        Loads PDF documents. Accepts either a folder path (string/Path)
        or a list of specific Path objects.
        """
        documents = []
        if isinstance(folder_or_files, (str, Path)):
            pdf_files = list(Path(folder_or_files).rglob("*.pdf"))
        else:
            pdf_files = folder_or_files

        print(f"Processing {len(pdf_files)} PDFs")
        for pdf in pdf_files:
            pdf_path = Path(pdf)
            try:
                loader = PDFLoader(str(pdf_path))
                pages = loader.extract_pages()
                documents.append(
                    {
                        "pages": pages,
                        "file_name": pdf_path.name,
                        "department": pdf_path.parent.name,
                        "path": str(pdf_path)
                    }
                )
            except Exception as e:
                print(f"Error loading {pdf_path}: {e}")
        return documents
