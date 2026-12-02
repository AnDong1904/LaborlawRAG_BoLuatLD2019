# LawHelper – Website chatbot

Website tối giản sử dụng pipeline trong `lawhelper.ipynb`.

## Pipeline được giữ lại
LLM1 chuẩn hóa câu hỏi thành `normalized_query`; LLM2 chọn tối đa hai văn bản dựa trên metadata rồi chọn một node phù hợp nhất, có thể truy xuất node liên quan của Bộ luật Lao động 2019; vector similarity search dùng `chunks.json`, `embeddings.npy`, mô hình `bkai-foundation-models/vietnamese-bi-encoder`, cosine similarity với threshold 0.50 và top-k 3; LLM3 trả lời với node cây là căn cứ chính, node Bộ luật gốc dùng để đối chiếu và vector chỉ bổ trợ. Nếu không có node cây phù hợp, hệ thống trả về câu trả lời fallback như notebook.

## Chạy trên Windows / macOS / Linux
1. Cài Python 3.10+.
2. Mở terminal tại thư mục dự án và cài thư viện: `python -m pip install -r requirements.txt`.
3. Thiết lập API key bằng biến môi trường `GEMINI_API_KEY` (không ghi key vào mã nguồn). Ví dụ PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY"`; macOS/Linux: `export GEMINI_API_KEY="YOUR_KEY"`.
4. Chạy backend: `python -m uvicorn backend.main:app --reload`.
5. Mở `frontend/index.html` trên trình duyệt. Frontend gọi API tại `http://127.0.0.1:8000`.

Kiểm tra backend tại `http://127.0.0.1:8000/api/health`.

## Ghi chú
Dữ liệu JSON tree và vector database trong gói được sao chép từ dự án gốc. Các file chứa API key của notebook/gói gốc không được đưa vào bản website. Mô hình embedding sẽ được tải về ở lần chạy đầu tiên. Tên model Gemini giữ theo notebook (`gemini-3.8-flash`); nếu tài khoản API không có quyền truy cập model này, cần thay bằng model Gemini mà tài khoản đang được cấp quyền, không cần thay đổi pipeline.
