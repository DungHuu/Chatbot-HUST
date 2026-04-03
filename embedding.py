from FlagEmbedding import BGEM3FlagModel

class DocumentEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-m3", use_fp16: bool = True):
        self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16)

    def get_embedding_dense(self, text: str):
        if not text.strip():
            print("Attempted to get embedding for empty text.")
            return []

        embedding = self.model.encode(
            text,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )
        return embedding["dense_vecs"].tolist()

    def embed_documents(self, docs):
        for i, doc in enumerate(docs):
            doc.metadata['dense_embedding'] = self.get_embedding_dense(doc.page_content)
        print(f"Đã gán embedding cho {len(docs)} tài liệu.")
        return docs
