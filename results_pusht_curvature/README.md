# Push-T · NanoJEPA và hai mô hình học độ cong, 30 epoch

**Cả hai biến thể dự đoán khối T tốt hơn ở 25 bước khi đọc latent bằng MLP. NanoJEPA dự đoán vị trí tác nhân tốt hơn và giữ lợi thế về vị trí khối T ở 100 bước.** Kết quả chưa cho thấy lợi thế nhất quán của hình học có cả hai dấu.

## Điều kiện so sánh

Giữ nguyên backbone NanoJEPA, seed train 1, 410.006 chuyển tiếp, batch 256, 1.601 cập nhật mỗi epoch, 30 epoch, AdamW và SIGReg 0,025. Mỗi mô hình mới có 4.015.688 tham số, thêm 8 tham số độ cong. MLP nhận cả 64 chiều và action, dự đoán dịch chuyển trong khung tiếp tuyến rồi cập nhật bằng exponential map. NanoJEPA gốc dự đoán trực tiếp latent sau một bước. So sánh với NanoJEPA chưa tách riêng tác dụng của thay đổi predictor.

Hai lượt đều dùng checkpoint epoch 30. Các cửa sổ expert, ảnh khởi tạo, trạng thái đích, số lần tiếp xúc và 22.784 chuỗi hành động đã được đối chiếu với [bộ đo trước](../results_pusht_physical/README.md). Các phương án CEM lấy từ NanoJEPA và Mixed Running D64 cũ. Đây là đánh giá dự đoán trên dữ liệu chung, chưa chạy planning kín vòng cho checkpoint mới.

- [Tự do](free/metrics.jsonl) khởi tạo bốn âm và bốn dương. Ngay epoch 1 cả tám đã dương. Cuối lượt cả tám gần trần +0,10.
- [Cân bằng](balanced/metrics.jsonl) ràng buộc tổng bằng 0, cuối lượt có bốn block gần −0,05 và bốn gần +0,05. Hai dấu được duy trì dưới ràng buộc, không thể suy ra dữ liệu tự chọn cấu trúc này.

## 1. Dự đoán vật lý

Trung bình trên 1.389 episode validation. Mỗi ô lần lượt là sai số vị trí tác nhân (px), vị trí khối T (px) và góc (°), càng thấp càng tốt. Dùng probe MLP fit riêng trên cùng 100.000 ảnh train.

| Bước môi trường | NanoJEPA | Tự do | Cân bằng |
|---:|---:|---:|---:|
| 5 | 3,61 / 2,74 / 1,64 | 4,31 / 2,09 / 1,18 | 4,08 / 2,12 / 1,17 |
| 10 | 4,46 / 3,45 / 2,17 | 5,41 / 2,88 / 1,75 | 4,85 / 2,89 / 1,69 |
| 25 | 6,54 / 6,85 / 4,53 | 8,09 / 6,49 / 3,89 | 7,20 / 6,43 / 3,95 |
| 50 | 9,12 / 14,42 / 9,95 | 12,17 / 14,51 / 9,16 | 10,81 / 14,43 / 9,05 |
| 100 | 13,60 / 26,12 / 17,08 | 21,48 / 28,05 / 16,33 | 19,75 / 27,92 / 16,59 |

Ở 25 bước, chênh lệch cân bằng trừ NanoJEPA có khoảng tin cậy 95% từ −0,68 đến −0,18 px cho khối T, từ −0,88 đến −0,30° cho góc và +0,34 đến +0,97 px cho tác nhân. Khi giải mã ảnh đích thật, sai số khối T lần lượt là 3,10 / 2,40 / 2,64 px. Một phần khác biệt có thể đến từ biểu diễn và probe. Với probe tuyến tính, vị trí khối T ở 25 bước có sai số 33,14 / 59,90 / 38,22 px, nên lợi thế không giữ qua cả hai loại probe.

## 2. Tác động của hành động

Mỗi ô là MSE chênh lệch trạng thái giữa hai phương án (thấp tốt) và cosine riêng của khối T (cao tốt). Cùng 256 điểm đầu, 30.720 cặp ngẫu nhiên và 14.336 cặp cho mỗi vòng CEM.

| Phương án | NanoJEPA | Tự do | Cân bằng |
|---|---:|---:|---:|
| Ngẫu nhiên | 2,585 / 0,568 | 2,777 / 0,581 | 2,526 / 0,590 |
| CEM vòng 10 | 4,855 / 0,576 | 5,021 / 0,583 | 4,946 / 0,593 |
| CEM vòng 30 | 1,787 / 0,541 | 1,836 / 0,537 | 1,809 / 0,551 |

Ở vòng 30, khoảng 95% của chênh lệch MSE so với NanoJEPA chứa 0 ở cả hai biến thể. Với bản cân bằng, khoảng này là [−0,045, +0,085].

## 3. Độ nhạy với nhiễu hành động

Cosine hướng thay đổi toàn trạng thái, càng cao càng tốt. Mỗi ô ghi BF16 / FP32 của predictor, cùng encoder và probe. Mỗi mức có 2.048 cặp.

| σ | NanoJEPA | Tự do | Cân bằng |
|---:|---:|---:|---:|
| 0,01 | 0,513 / 0,834 | 0,617 / 0,785 | 0,615 / 0,810 |
| 0,03 | 0,754 / 0,839 | 0,749 / 0,789 | 0,773 / 0,814 |
| 0,1 | 0,835 / 0,845 | 0,790 / 0,795 | 0,815 / 0,819 |
| 0,3 | 0,849 / 0,851 | 0,808 / 0,808 | 0,827 / 0,827 |
| 1 | 0,859 / 0,859 | 0,850 / 0,850 | 0,856 / 0,856 |

Ở σ = 0,01, cả hai bản mới hơn baseline trong BF16. Thứ tự đảo khi predictor dùng FP32. Không nên diễn giải đây là ưu thế hình học độc lập với độ chính xác số.

## Dữ liệu

[Kết quả tự do](free/summary.json) và [cân bằng](balanced/summary.json) có cả MLP và linear. Khoảng 95% dùng 2.000 bootstrap ghép cặp theo episode, chưa đo biến thiên giữa seed huấn luyện. [Cấu hình và cách chạy](../MIXED_CURVATURE.md). Checkpoint trên GX10 nằm dưới `~/projects/mixedwm/nano/curvature.gxsSnsGk/{train,balanced}/epoch30.pt`. Các thư mục `eval_train` và `eval_balanced` lưu mảng dự đoán.
