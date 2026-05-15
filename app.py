import streamlit as st
import os
from dotenv import load_dotenv
from rag_engine import ECommerceRAG 

# Cấu hình giao diện
st.set_page_config(page_title="Học tập TMĐT AI", layout="wide")

# Khởi tạo Logic
if "bot" not in st.session_state:
    st.session_state.bot = ECommerceRAG()
    st.session_state.chat_history = []

st.title("🤖 Chatbot Hỗ trợ học tập: Website TMĐT")

# Sidebar để tải file
with st.sidebar:
    st.header("📚 Tài liệu bài giảng")
    uploaded_file = st.file_uploader("Tải file PDF lên", type="pdf")
    if uploaded_file:
        with open("temp_doc.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        with st.spinner("Đang học nội dung..."):
            st.session_state.bot.build_knowledge_base("temp_doc.pdf")
            st.success("Sẵn sàng!")

# Khung chat chính
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Hỏi tôi về bài giảng TMĐT..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = st.session_state.bot.get_answer(prompt)
        st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})