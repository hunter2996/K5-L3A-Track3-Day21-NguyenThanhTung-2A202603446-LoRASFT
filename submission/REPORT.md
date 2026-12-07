# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Thanh Tùng (2A202603446 - Cá nhân) · Máy: Colab T4 · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NguyenThanhTung-2A202603446-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1-miBIMS6ij7N0N0j79v4Bym-QW0ft03w?usp=sharing · Công cụ AI đã dùng: Antigravity (hỗ trợ cấu trúc repo và hướng dẫn quy trình)

## 1 · Mask audit
Chỉ 37 / 1194 token (3.1%) thuộc quyết định cuối `<tool_call>…</tool_call><|im_end|>` được tính loss; toàn bộ system prompt, lịch sử hội thoại và `<tool_response>` đều bị loại (`tool results supervised = False`). Việc loại bỏ tool result nhằm tránh dạy model tự bịa observation của thế giới, đồng thời giữ cho prompt lúc inference là prefix chính xác của chuỗi training.

## 2 · Train
Config: r=16, α=32, all-linear (10,092,544 trainable params), lr=2e-4, 1 epoch · rows: 1040 · thời gian: 11.3 phút.
Loss giảm trên tập train chỉ cho thấy model đang khớp dần vào phân phối câu trả lời trong tập huấn luyện, không đảm bảo model gọi đúng tool và đạt trạng thái SQLite đúng trên tập dev chưa từng thấy — vì vậy không dùng loss để chọn adapter hay kết luận chất lượng.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.27 | 13283 |
| adapted | zero | 0.93 | 3553 |
| regression: contract còn lại | base → adapted | 0.17 → 0.37 | |

Kết luận: LoRA SFT thắng áp đảo prompt mạnh nhất (`few-shot`) của chính model base trên contract `tool`: `pass^k` tăng từ `0.27` lên `0.93` (và `pass^1` từ `0.30` lên `0.95`), đồng thời giảm ~3.7× lượng token tiêu tốn cho mỗi task giải được (`13283 → 3553` token vì không cần nhồi ví dụ few-shot vào prompt và ít lượt hỏng hơn). Trên contract `sql` không được train (regression check), adapter không bị suy giảm mà còn tăng từ `0.17` lên `0.37` (đặc biệt tỉ lệ đúng format tăng từ `0.68` lên `1.00`).

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.90 |
| n21-f16.gguf | 1198.2 | 0.93 |
| n21-Q8_0.gguf | 639.4 | 0.93 |
| n21-Q4_K_M.gguf | 396.7 | 0.90 |

Quá trình merge, export sang GGUF và quantize xuống `Q8_0` (639.4 MB) hay `Q4_K_M` (396.7 MB) không làm mất điểm so với bản HF trước export (`0.90` trên cùng tập dev slice 30 task, thậm chí `f16` và `Q8_0` đạt `0.93`). Chat template được nhúng trực tiếp vào file GGUF (`template_in_gguf = true`) và `llama-server` nhận đúng `template_kwargs`.

## 5 · Điều chúng tôi chưa chắc
Phép đo mới thực hiện với `k = 3`, một seed huấn luyện duy nhất, và chạy trên Google Colab T4 GPU (riêng bước 4 export đánh giá trên slice `--limit 30` task dev). Kết quả có thể dao động nhẹ nếu đổi seed, nhiệt độ sinh (`temperature = 0.7`), hoặc chạy trên một tập task thực tế ngoài dữ liệu synthetic LogiX-VN.
