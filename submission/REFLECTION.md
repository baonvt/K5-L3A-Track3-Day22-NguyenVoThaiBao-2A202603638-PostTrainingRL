# Phản tư Day 22

1. Với giả định tám mẫu Bernoulli độc lập cùng xác suất đúng p=0,95, xác suất zero-std là p^8+(1-p)^8 = 0,66342043 (66,34%). Khi mọi reward bằng nhau, advantage trong nhóm bằng 0; với beta=0, nhóm không đóng góp gradient từ objective này. **CHƯA ĐO** `frac_reward_zero_std` thực tế vì chưa train GPU.

2. **CHƯA ĐO** P(đúng | đạt C1) và mức tăng của hai yếu tố vì chưa có raw completion. Tính bằng số completion đúng trong các completion đạt C1 chia cho tổng số completion đạt C1; báo riêng format rate và accuracy có điều kiện, cùng mẫu số.

3. pass@1 phản ánh khả năng đúng ở một lần lấy mẫu, còn pass@4 phản ánh khả năng có ít nhất một mẫu đúng trong bốn mẫu. Một model đa dạng hơn có thể tạo thêm lời giải đúng ở các lần thử sau dù pass@1 thấp hơn; entropy chỉ là tín hiệu phân tán, không tự đảm bảo chất lượng. **CHƯA ĐO** bảng checkpoint.

4. **CHƯA ĐO** CI DAPO − GRPO. Nếu minh họa một tỷ lệ Bernoulli độc lập với n=200 và p=0,5, SE xấp xỉ sqrt(0,25/200)=0,03536; biên 95% xấp xỉ 0,0693. Để biên sai số 0,03 cần khoảng 1068 mẫu theo xấp xỉ chuẩn trường hợp xấu nhất. Đây là tính cho một tỷ lệ, không phải SE của chênh lệch ghép cặp; chênh lệch cần phương sai của hiệu theo ID, tương quan và phân tầng theo họ.

5. Kể cả khi có khác biệt, không thể gán nguyên nhân cho một thành phần vì dữ liệu, loss, clip, mask và reward cùng đổi. Thí nghiệm tiếp theo trên dev: cố định model, seed, dữ liệu, decode và mọi cấu hình khác, chỉ thay một thành phần; lặp nhiều seed và dùng so sánh ghép cặp.

6. Theo dõi FPR của verifier yếu, khoảng chênh điểm giữa verifier yếu và C1 theo họ, cùng tỷ lệ format và correctness độc lập. Reward train tăng có thể do khai thác điểm yếu của verifier hoặc thay đổi định dạng mà không cải thiện lời giải.

7. RLVR phù hợp bài tính hoặc sinh mã có test tự động đáng tin cậy: thu nhãn đúng/sai từ verifier. SFT phù hợp học định dạng hoặc kỹ năng từ cặp đầu vào–đáp án mẫu. DPO phù hợp khi thu được cặp câu trả lời cùng prompt và lựa chọn ưu tiên của người đánh giá. Cần cân nhắc độ tin cậy và chi phí của từng tín hiệu.

## Khai báo AI

Đã dùng OpenAI Codex để đọc quy định và mã, kiểm tra các test, tính số liệu từ dữ liệu có sẵn, soạn báo cáo và phản tư. Trong các lần rà soát ngày 08–09/12/2026, Codex đối chiếu lịch sử commit với phạm vi tệp được sửa, kiểm hash frozen, chạy lại test và lệnh tự chấm, cập nhật nguồn kiểm chứng và bảng trạng thái checkpoint trong báo cáo. Codex còn hỗ trợ thao tác notebook Colab để chạy smoke, train và cấu hình lưu artifact trên Drive; bộ kết quả GPU chưa đầy đủ nên không được dùng làm số liệu của bản nộp CPU này. Kiểm lại bằng lệnh pytest và đối chiếu tệp nguồn được dẫn; cần tự đọc, kiểm chứng và giải thích nội dung trước khi nộp.
