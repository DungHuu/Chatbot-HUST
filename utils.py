import os

from FlagEmbedding import BGEM3FlagModel, FlagReranker
import pymongo
import google.generativeai as genai
from typing import List, Optional, Dict
from dotenv import load_dotenv
import os

load_dotenv()

class ModelWrapper:
    _instance = None

    def __init__(self,
                 mongo_uri: Optional[str] = None,
                 mongo_db: str = "demo",
                 mongo_collection: str = "test",
                 api_key: Optional[str] = None):
        if mongo_uri is None:
            mongo_uri = os.getenv("MONGO_URL")
        if api_key is None:
            api_key = os.getenv("GOOGLE_API_KEY")
        # Load embedding model và reranker
        self.model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False, cache_dir="model/BAAI_bge-m3")
        self.reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=False, cache_dir="model/BAAI_bge-reranker-v2-m3")

        # Kết nối MongoDB
        self.mongo_client = pymongo.MongoClient(mongo_uri)
        self.db = self.mongo_client[mongo_db]
        self.collection = self.db[mongo_collection]

        # Khởi tạo API Gemini
        genai.configure(api_key=api_key)
        self.model_ai = genai.GenerativeModel('gemini-2.0-flash')

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = ModelWrapper()
        return cls._instance

    def get_embedding_dense(self, text: str) -> List[float]:
        if not text.strip():
            return []
        embedding = self.model.encode(text, return_dense=True, return_sparse=False, return_colbert_vecs=False)
        return embedding.get("dense_vecs", []).tolist()

    def vector_search(self, query: str, top_k: int = 5, num_candidates: int = 20) -> List[Dict]:
        query_embedding = self.get_embedding_dense(query)
        if not query_embedding:
            return []

        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "queryVector": query_embedding,
                    "path": "embedding",
                    "numCandidates": num_candidates,
                    "limit": top_k,
                }
            },
            {"$unset": "embedding"},
            {
                "$project": {
                    "source": 1,
                    "headings": 1,
                    "page_content": 1,
                    "score": {"$meta": "vectorSearchScore"}
                }
            }
        ]

        results = list(self.collection.aggregate(pipeline))
        return results

    # def rerank_results(self, query: str, results: List[Dict], top_k: Optional[int] = None) -> List[Dict]:
    #     if not results:
    #         return []
    #
    #     queries = [query] * len(results)
    #     docs = [doc.get("page_content", "") for doc in results]
    #
    #     # compute_score chỉ nhận 1 argument: list pairs [(q, d), ...]
    #     pairs = list(zip(queries, docs))
    #     scores = self.reranker.compute_score(pairs, normalize=True)
    #
    #     for doc, score in zip(results, scores):
    #         doc["score"] = score
    #
    #     results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
    #     return results_sorted[:top_k] if top_k else results_sorted

    def build_prompt(self, user_question: str, docs: List[Dict]) -> str:
        context = []
        for i, doc in enumerate(docs):
            src = doc.get("source", "")
            content = doc.get("page_content", "")
            context.append(f"### Nguồn {i + 1}: {src}\n{content}\n")

        full_context = "\n---\n".join(context)
        prompt = f"""
Bạn là một trợ lý chatbot chuyên nghiệp hỗ trợ sinh viên, chỉ trả lời câu hỏi dựa trên các tài liệu được cung cấp dưới đây.

---
**Các Tài liệu Tham khảo:**
{full_context}
---

**Câu hỏi:**
"{user_question}"

Dựa trên các tài liệu tham khảo, hãy trả lời câu hỏi một cách chính xác dựa trên các thông tin trên, rõ ràng, đầy đủ (không cần trích nguồn). Nếu thông tin không có trong các tài liệu, hãy nói rằng bạn không tìm thấy câu trả lời trong dữ liệu được cung cấp.
"""
        return prompt

    def ask_gemini(self, prompt: str) -> str:
        chat = self.model_ai.start_chat()
        response = chat.send_message(prompt)
        return response.text


# Hàm tiện lợi bên ngoài
def get_embedding_dense(text: str) -> List[float]:
    return ModelWrapper.get_instance().get_embedding_dense(text)


def vector_search(query: str, top_k: int = 5) -> List[Dict]:
    return ModelWrapper.get_instance().vector_search(query, top_k=top_k)


def rerank_results(query: str, results: List[Dict], top_k: Optional[int] = None) -> List[Dict]:
    return ModelWrapper.get_instance().rerank_results(query, results, top_k=top_k)


def build_prompt(user_question: str, docs: List[Dict]) -> str:
    return ModelWrapper.get_instance().build_prompt(user_question, docs)


def ask_gemini(prompt: str) -> str:
    return ModelWrapper.get_instance().ask_gemini(prompt)
