import os
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker

class DocumentChunker:
    def __init__(self, data_dir: str, embed_model_id: str = "intfloat/multilingual-e5-base"):
        self.data_dir = data_dir
        self.embed_model_id = embed_model_id
        self.pdf_files = self._get_pdf_files()
        self.loader = None
        self.docs = []

    def _get_pdf_files(self):
        return [
            os.path.join(self.data_dir, fname)
            for fname in os.listdir(self.data_dir)
            if fname.lower().endswith(".pdf")
        ]

    def load_and_chunk(self):
        if not self.pdf_files:
            print("Không tìm thấy file PDF trong thư mục.")
            return []

        self.loader = DoclingLoader(
            file_path=self.pdf_files,
            export_type=ExportType.DOC_CHUNKS,
            chunker=HybridChunker(tokenizer=self.embed_model_id),
        )
        self.docs = self.loader.load()
        print(f"Đã load {len(self.docs)} tài liệu.")
        return self.docs

    def get_chunk_count(self):
        return len(self.docs)