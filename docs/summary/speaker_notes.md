# Speaker notes

## Nhi · Content slides 9–10 · 3 minutes

[Slide source](../presentation/limitations_and_conclusion.tex) · [Failure analysis](../results/error_analysis.md)

### 0:00–1:25 · Slide 9 — Failure analysis and limitations

“Từ phần đánh giá của Thịnh, mình muốn nhìn kỹ hơn vào lý do một trang đúng có thể bị xếp thấp. Với BM25, điều đầu tiên cần xem là văn bản thực sự có trong chỉ mục. Nếu OCR bỏ sót nhãn của biểu đồ hay làm mất nội dung ô bảng, hệ thống có thể thiếu từ cần thiết để tìm trang. Với ColPali, mình sẽ mở cả trang được gán nhãn và trang xếp cao hơn, rồi xem chữ nhỏ, bố cục tương tự hoặc nhãn liên quan có giải thích được thứ hạng không.

Hình bên phải là ví dụ từ bài báo. Vùng quanh chữ *hourly*, *hours* và một phần trục giờ có điểm tương đồng cao với token *hour*. Hình này cho thấy MaxSim có thể dùng tín hiệu từ biểu đồ. Để biết trang xếp thứ mấy, còn phải so với các trang ứng viên khác. Trên DocVQA, tác giả báo cáo Recall@1 là 45,6 trên thang 100. Thứ hạng đầu tiên vẫn còn nhiều trường hợp bỏ sót.”

Nếu có kết quả Kaggle, dùng khoảng 30 giây ở đoạn này để trình bày một truy vấn thật: nêu trang đúng, hạng của mỗi hệ và chi tiết trên trang hoặc trong OCR giúp giải thích chênh lệch. Rút ngắn phần heatmap để giữ thời lượng. [Nguồn heatmap và Recall@1, Hình 3 và Bảng 6](../assets/ColPali.pdf)

### 1:25–2:50 · Slide 10 — Conclusion and possible improvements

“Kết quả công bố trên ViDoRe là 81,3 nDCG@5 cho ColPali và 65,5 cho Unstructured kết hợp OCR và BM25. Nhờ mã hóa ảnh trang trực tiếp, ColPali bỏ qua các bước xử lý mà pipeline đối chứng của bài báo cần. Đổi lại, embedding chưa nén chiếm khoảng 257,5 KiB mỗi trang, và khi truy vấn, MaxSim phải so khớp nhiều vector.

Thử nghiệm nhỏ của nhóm tập trung vào một tập trang và truy vấn có nhãn cố định. Kết quả phụ thuộc vào tập trang được chọn, cách trích văn bản, và điều kiện đo trên Kaggle. Nếu phân tích cho thấy OCR làm mất từ quan trọng, hướng thử tiếp theo là chạy lại BM25 với OCR tốt hơn. Nếu dung lượng là vấn đề, có thể thử gộp vector của ColPali và kiểm tra riêng những trang dày chữ.”

Khi có số đo nhóm, thêm một câu kết nêu kết quả chính và phạm vi tập đánh giá. [Nguồn kết quả và tài nguyên, Bảng 2, §5.2 và Phụ lục B](../assets/ColPali.pdf)

### 2:50–3:00 · Close

“Đó là phần kết luận của nhóm. Cảm ơn thầy và các bạn. Nhóm sẵn sàng trả lời câu hỏi.”
