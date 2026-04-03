import os
import pymongo
from typing import List
from dotenv import load_dotenv
from chunk import DocumentChunker
from embedding import DocumentEmbedder

class MongoVectorStore:
    def __init__(self, db_name="demo", collection_name="test", mongo_env_var="MONGO_URL"):
        load_dotenv()
        self.mongo_uri = os.getenv(mongo_env_var)
        if not self.mongo_uri:
            raise ValueError(f"{mongo_env_var} không được thiết lập trong file .env")

        self.client = None
        self.db_name = db_name
        self.collection_name = collection_name
        self._connect()

    def _connect(self):
        try:
            self.client = pymongo.MongoClient(self.mongo_uri, serverSelectionTimeoutMS=5000)
            # Gửi một request để kiểm tra kết nối
            self.client.admin.command('ping')
            print("✅ Kết nối MongoDB thành công")
        except pymongo.errors.PyMongoError as e:
            self.client = None
            print(f"❌ Lỗi kết nối MongoDB: {e}")

    def is_connected(self):
        if self.client is None:
            return False
        try:
            self.client.admin.command("ping")
            return True
        except pymongo.errors.PyMongoError:
            return False

    def insert_documents(self, docs):
        if not self.is_connected():
            print("❌ Không thể insert: mất kết nối tới MongoDB.")
            return

        db = self.client[self.db_name]
        collection = db[self.collection_name]

        collection.delete_many({})

        docs_to_insert = []
        for doc in docs:
            mongo_doc = {
                "source": str(doc.metadata.get("source")),
                "headings": ''.join(doc.metadata.get("dl_meta", {}).get("headings", [])),
                "embedding": doc.metadata.get("dense_embedding", []),
                "page_content": doc.page_content
            }
            docs_to_insert.append(mongo_doc)

        if docs_to_insert:
            collection.insert_many(docs_to_insert)
            print(f"✅ Đã insert {len(docs_to_insert)} document vào MongoDB")
        else:
            print("⚠️ Không có document nào để insert")

chunker = DocumentChunker(data_dir="Data")
docs = chunker.load_and_chunk()

embedder = DocumentEmbedder()
docs = embedder.embed_documents(docs)

mongo_store = MongoVectorStore(db_name="demo", collection_name="test")
mongo_store.insert_documents(docs)

