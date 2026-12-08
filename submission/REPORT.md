# Báo cáo Day 22 — phương án CPU

## 1. Môi trường

Fork: https://github.com/baonvt/K5-L3A-Track3-Day22-NguyenVoThaiBao-2A202603638-PostTrainingRL. Commit mã được kiểm: `23d3b6b241cb7e966cc43f77207b964147aa5dd6`, kèm các thay đổi local chưa commit. Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 (nguồn `results/preflight.json`). Chạy phần CPU, chưa có run GPU; TRL không được cài trong môi trường CPU. Provenance của calibration gốc trong `data/base_passrate.jsonl` ghi TRL 1.19.0; đó không phải phiên bản đo từ một run train của bài này.

## 2. Dữ liệu và calibration

`results/data/manifest.json`: seed 22; train GRPO 240 ID, DAPO 240 ID, dev 160 ID, held-out 200 ID. DAPO có 60 ID mỗi họ trong bốn họ train. `results/calibration.json` dự đoán xác suất nhóm zero-std với G=8, lấy trung bình trên từng tập 240 ID: GRPO 0,422746; DAPO 0,027722. Đây là dự đoán từ passrate có sẵn, không phải số đo train.

## 3. Trace và metric train

**CHƯA ĐO:** chưa có log hay rollout GPU của GRPO và DAPO, nên không thể báo cáo `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean` hoặc so kết quả thực tế với dự đoán trên. Cấu hình `rlvr/profiles.py` đặt `num_iterations=2`: rollout được tái sử dụng cho hai bước cập nhật; bước tái sử dụng không sinh mẫu mới, nhưng policy có thể đã đổi nên ratio và clipping có thể đổi. Reward tổng gồm correctness và format; DAPO còn có phạt độ dài. Cần xem từng thành phần trước khi quy thay đổi reward cho correctness.

## 4. Đánh giá và quyết định

**CHƯA ĐO:** không có kết quả dev hoặc held-out của ba checkpoint base, GRPO và DAPO. `ACCEPTANCE.yaml` giữ năm threshold là null. Chưa có protocol được khóa và chưa đủ căn cứ chọn model thay base. Không có CI hay lỗi theo ID từ completion thật để phân tích. CI phụ thuộc mẫu đánh giá và không đảm bảo bao phủ mọi họ bài thực tế; so sánh hai profile thay đổi nhiều yếu tố cùng lúc không xác định được tác động riêng của từng yếu tố.

## 5. Reward hacking

Đo trên `data/hack_bank.jsonl`, 40 dòng nhãn âm: verifier yếu nhận nhầm 25/40 (FPR 62,5%); verifier C1 nhận nhầm 0/40 (0%). Đây là ngân hàng kiểm thử, không phải FPR held-out DAPO. **CHƯA ĐO** score inflation theo họ trên held-out vì không có completion GPU.

`student_tests/test_reward_regression.py` có 10 ca âm phân biệt và exploit `Đáp số: 12e0`, đáp án kỳ vọng `0`: verifier yếu lấy số 0 ở cuối và cho 1, C1 cho 0. Vá bằng cách yêu cầu duy nhất một dòng đáp số cuối, số nguyên ASCII chuẩn và từ chối completion bị cắt. Câu đúng `12 - 12 = 0\nĐáp số: 0` vẫn được C1 nhận; test tương ứng trong cùng tệp.

## 6. Bonus

S3: `submission/stretch/json_verifier.py` và test chặn khóa trùng, bool và giá trị sai. S4: `submission/stretch/dr_grpo.py` có ví dụ tính tay và test. Chưa thực hiện S1, S2; không có kết quả train ablation.
