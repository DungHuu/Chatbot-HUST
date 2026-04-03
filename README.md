# 🚀 Chatbot hỗ trợ sinh viên

Dự án **Chatbot hỗ trợ sinh viên** trong việc giải đáp thắc mắc liên quan đến quy chế đào tạo, thủ tục hành chính, quy định, ... dựa trên tài liệu, giúp sinh viên tiết kiệm thời gian tìm đọc. 

---

## 🏗️ Công nghệ sử dụng
* **Document Parsing**: Docling
* **LLM:** Google Gemini API
* **Vector Database:** MongoDB Atlas
* **Embedding Model:** BAAI/bge-m3 (từ Hugging Face)
* **Interface:** Streamlit

---

## 🤖 Tính năng chính
* Chatbot hỏi đáp thông tin liên quan đến quy chế đào tạo, thủ tục hành chính, quy định, ... của Đại học Bách khoa Hà Nội. 
* Chatbot sử dụng kiến trúc RAG.
* Tạo vector database từ các file PDF (xử lý bằng Docling).
* Tìm kiếm embedding qua MongoDB Atlas.
---

## 📂 Cấu trúc thư mục

```
project/
│
├── Data/                           # Các tài liệu ở định dạng PDF
├── model/                   
│   └── BAAI_bge-m3/                # Thư mục chứa mô hình Embedding local
|   └── BAAI_bge-reranker-v2-m3/    # Thư mục chứa mô hình Reranking local
├── app.py/                         # File chạy chính
├── chunk.py/                       # Đọc và chunk tài liệu
├── embedding.py                    # Embed các chunk tài liệu
├── vector_strore.py                # Tạo vector db  
├── utils.py                        # Đóng gói các hàm tiện lợi
├── requirements.txt                # Danh sách thư viện cần thiết
├── README.md
├── LICENSE
└── .env                            # Biến môi trường
```

## 🔧 1. Cài đặt môi trường

### Clone project

```bash
git https://github.com/NguyenDungHuu/Chatbot_HUST.git
```

### Tạo môi trường Python

```bash
python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows
```

### Cài đặt thư viện

```bash
pip install -r requirements.txt
```

---

## 🔑 2. Tạo file `.env`

Tạo file `.env` ở thư mục gốc:

```
GOOGLE_API_KEY=<your-api-key>
MONGO_URL = <your-mongodb-atlas-url>
```

---

## 🧠 3. Tải mô hình Embedding

Mô hình không kèm theo repo để giảm dung lượng.

Tạo folder `model` trong thư mục dự án và tải từ Hugging Face:

👉 https://huggingface.co/BAAI/bge-m3

👉 https://huggingface.co/BAAI/bge-reranker-v2-m3

---

## 📚 4. Tạo vector database
```bash
python vector_strore.py
```

---
## ▶️ 5. Chạy ứng dụng

```bash
streamlit run app.py
```

Ứng dụng chạy tại:

```
http://localhost:8501
```

---
