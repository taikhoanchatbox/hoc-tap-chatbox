import os
import google.generativeai as genai
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

# Nạp biến môi trường từ file .env
load_dotenv()

# Định nghĩa lớp Embeddings giả lập (để FAISS hoạt động không cần tốn phí API)
class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[0.1] * 768 for _ in texts]
    def embed_query(self, text):
        return [0.1] * 768

class ECommerceRAG:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Không tìm thấy GOOGLE_API_KEY trong file .env")
        
        # Cấu hình thư viện Google Generative AI
        genai.configure(api_key=api_key)
        
        # SỬ DỤNG MODEL 2.0 FLASH (Dựa trên danh sách tài khoản của bạn)
        # Thay đổi từ gemini-2.0-flash sang bản 1.5 ổn định hơn cho tài khoản Free
        # Đây là model đời cũ nhưng hạn mức (quota) thường rất cao và ổn định cho Free Tier
        # Trong hàm __init__, hãy sửa lại như sau:
        self.model = genai.GenerativeModel('gemini-flash-latest')
        self.vector_store = None

    def build_knowledge_base(self, pdf_path):
        try:
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            
            # Chia nhỏ văn bản để AI dễ đọc
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            docs = text_splitter.split_documents(pages)
            
            # Lưu vào cơ sở dữ liệu vector
            self.vector_store = FAISS.from_documents(docs, GeminiEmbeddings())
            return True
        except Exception as e:
            print(f"Lỗi xử lý PDF: {e}")
            return False

    def get_answer(self, question):
        if not self.vector_store:
            return "🤖: Vui lòng tải tài liệu bài giảng lên trước nhé."
        
        try:
            # Tìm kiếm thông tin liên quan trong PDF
            related_docs = self.vector_store.similarity_search(question, k=3)
            context = "\n".join([doc.page_content for doc in related_docs])
            
            # Tạo prompt hướng dẫn cho AI
            prompt = (
                f"Bạn là trợ lý học tập thông minh.\n"
                f"Dựa trên nội dung sau từ tài liệu PDF: {context}\n\n"
                f"Hãy trả lời câu hỏi của người dùng một cách chi tiết: {question}"
            )
            
            # GỌI AI BẰNG THƯ VIỆN CHÍNH THỨC (Cực kỳ ngắn gọn)
            response = self.model.generate_content(prompt)
            
            return response.text
                
        except Exception as e:
            # Xử lý lỗi nếu model bị quá tải hoặc sai cấu hình
            return f"❌ Lỗi AI: {str(e)}"