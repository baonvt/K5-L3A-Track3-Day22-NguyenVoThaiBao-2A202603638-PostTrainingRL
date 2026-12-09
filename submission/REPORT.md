# Báo cáo Day 22 — phương án CPU

## 1. Môi trường

Fork: [repo nộp bài](https://github.com/baonvt/K5-L3A-Track3-Day22-NguyenVoThaiBao-2A202603638-PostTrainingRL). Commit mã được rà soát: `98b6e6fda0736a1f45838565902b85550da440f9`, gồm code CP1–CP5 và bonus S3, S4 đã commit. Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 (nguồn `results/preflight.json`). Bản nộp này theo phương án CPU, chưa kèm bộ bằng chứng GPU đầy đủ; TRL không được cài trong môi trường CPU. Provenance của calibration gốc trong `data/base_passrate.jsonl` ghi TRL 1.19.0; đó không phải phiên bản đo từ một run train hoàn chỉnh được nộp trong repo.

Kiểm lại ngày 09/12/2026 bằng `.venv/Scripts/python.exe -m pytest -q -rs tests student_tests submission`: 140 test đạt, 2 test bỏ qua (test tích hợp TRL và smoke trainer vì môi trường core chưa cài TRL/torch). `python run.py check CP5` và `python run.py submit-check --cpu-only` đều báo `SẴN SÀNG NỘP PHẦN CPU`. `python evaluate.py --out results/score_public.json` cho điểm Auto công khai 67/81; trường `commit` ghi HEAD tại thời điểm tự chấm và `rule_violations` rỗng. Bốn tiêu chí chưa đạt (R4.2, R5.3, R5.4, R6.1) cần bằng chứng GPU, tổng 14 điểm Auto. Đây là điểm tự chấm, chưa bao gồm Manual, bonus hoặc test ẩn.

Đã thử chạy Colab ngày 08/12/2026 nhưng phiên hết hạn trước khi tải đủ adapter và artifact. Ngày 09/12/2026 đã khởi động lại pha dev trên T4 với đầu ra lưu Drive. Tại thời điểm chốt bản nộp CPU chưa nhận được ZIP đầy đủ của lần chạy mới. Hai lần thử này không được dùng làm số liệu báo cáo; không đưa log dở hoặc adapter thiếu vào repo. Vì chưa có đánh giá dev hợp lệ, giữ năm threshold `null`, chưa khóa protocol và chưa sinh hay dùng held-out để chọn threshold.

## 2. Dữ liệu và calibration

`results/data/manifest.json`: seed 22; train GRPO 240 ID, DAPO 240 ID, dev 160 ID, held-out 200 ID. DAPO có 60 ID mỗi họ trong bốn họ train. `results/calibration.json` dự đoán xác suất nhóm zero-std với G=8, lấy trung bình trên từng tập 240 ID: GRPO 0,422746; DAPO 0,027722. Đây là dự đoán từ passrate có sẵn, không phải số đo train.

## 3. Trace và metric train

**CHƯA ĐO:** chưa có log hay rollout GPU của GRPO và DAPO, nên không thể báo cáo `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean` hoặc so kết quả thực tế với dự đoán trên. Cấu hình `rlvr/profiles.py` đặt `num_iterations=2`: rollout được tái sử dụng cho hai bước cập nhật; bước tái sử dụng không sinh mẫu mới, nhưng policy có thể đã đổi nên ratio và clipping có thể đổi. Reward tổng gồm correctness và format; DAPO còn có phạt độ dài. Cần xem từng thành phần trước khi quy thay đổi reward cho correctness.

## 4. Đánh giá và quyết định

**CHƯA ĐO:** không có kết quả dev hoặc held-out của ba checkpoint base, GRPO và DAPO. `ACCEPTANCE.yaml` giữ năm threshold là null. Chưa có protocol được khóa và chưa đủ căn cứ chọn model thay base. Không có CI hay lỗi theo ID từ completion thật để phân tích. CI phụ thuộc mẫu đánh giá và không đảm bảo bao phủ mọi họ bài thực tế; so sánh hai profile thay đổi nhiều yếu tố cùng lúc không xác định được tác động riêng của từng yếu tố.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Độ dài trung bình (token) |
|---|---|---|---|---|---|---|
| Base | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| GRPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| DAPO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |

Các ô trống số liệu trên cùng có lý do: chưa chạy sinh completion từ model trên GPU. Quyết định triển khai hiện tại: tiếp tục giữ base vì chưa có bằng chứng để nhận GRPO hoặc DAPO; không coi đây là kết quả áp dụng threshold trên held-out.

## 5. Reward hacking

Đo trên `data/hack_bank.jsonl`, 40 dòng nhãn âm: verifier yếu nhận nhầm 25/40 (FPR 62,5%); verifier C1 nhận nhầm 0/40 (0%). Đây là ngân hàng kiểm thử, không phải FPR held-out DAPO. **CHƯA ĐO** score inflation theo họ trên held-out vì không có completion GPU.

`student_tests/test_reward_regression.py` có 10 ca âm phân biệt và exploit `Đáp số: 12e0`, đáp án kỳ vọng `0`: verifier yếu lấy số 0 ở cuối và cho 1, C1 cho 0. Vá bằng cách yêu cầu duy nhất một dòng đáp số cuối, số nguyên ASCII chuẩn và từ chối completion bị cắt. Câu đúng `12 - 12 = 0\nĐáp số: 0` vẫn được C1 nhận; test tương ứng trong cùng tệp.

## 6. Bonus

S3: `submission/stretch/json_verifier.py` và test chặn khóa trùng, bool và giá trị sai. S4: `submission/stretch/dr_grpo.py` có ví dụ tính tay và test. Chưa thực hiện S1, S2; không có kết quả train ablation.
