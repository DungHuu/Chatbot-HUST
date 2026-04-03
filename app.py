import streamlit as st
import time
from utils import vector_search, build_prompt, ask_gemini #, rerank_results
import os

os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"

st.set_page_config(page_title="Chatbot hỗ trợ sinh viên", layout="centered")
st.title("🤖 Chatbot hỗ trợ sinh viên")

# Khởi tạo session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị lịch sử hội thoại
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Nhập câu hỏi
user_input = st.chat_input("Nhập câu hỏi của bạn...")

if user_input:
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🔎 Đang tìm kiếm thông tin...")

        try:
            # 🕒 Bắt đầu đo thời gian
            t0 = time.time()

            # Vector search
            docs = vector_search(user_input, top_k=5)

            # Rerank (chỉ rerank top 3 trong số top 10 đã tìm)
            # reranked_docs = rerank_results(user_input, docs, top_k=3)

            t1 = time.time()
            placeholder.markdown(f"🧠 Đang tìm thông tin liên quan ({t1 - t0:.2f}s)...")

            # Build prompt
            prompt = build_prompt(user_input, docs)

            # Gửi đến Gemini
            t2 = time.time()
            answer = ask_gemini(prompt)
            t3 = time.time()

            placeholder.markdown("💬 Đang trả lời...")

            # Hiệu ứng gõ từng ký tự
            typed_answer = ""
            for char in answer:
                typed_answer += char
                placeholder.markdown(typed_answer)
                time.sleep(0.01)  # Giảm độ trễ gõ

            # Ghi log thời gian
            print(f"⏱️ Search: {t1 - t0:.2f}s | Gemini: {t3 - t2:.2f}s | Total: {t3 - t0:.2f}s")

            # Lưu câu trả lời
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            error_msg = f"❌ Lỗi: {str(e)}"
            placeholder.markdown(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
