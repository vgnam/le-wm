# Grid9 · Nhánh E, 1.302.792 tham số, D32

**E đạt 60,9% trên sáu level**, so với 61,9% của Mixed D32 dùng whitening và 74,3% của NanoJEPA D64. E giữ độ cong cả hai dấu ở cả 18 checkpoint. Mức tăng lớn nhất so với Mixed D32 cũ là trên L3 Push (+14,7 điểm phần trăm), còn mức giảm lớn nhất ở L5 Wind (−17,3 điểm).

![Tỷ lệ thành công và độ cong trên sáu level](grid9.png)

[Hình vector](grid9.svg) · [Kết quả và độ cong từng seed](summary.json) · [Dữ liệu đối chứng](references.json) · [Nhật ký chạy](queue.log)

## Tỷ lệ thành công

Các cột seed là kết quả E theo phần trăm. Hai cột cuối ghi mức chênh giữa E và từng đối chứng theo điểm phần trăm, tính trước khi làm tròn.

| Level | Seed 1 | Seed 2 | Seed 3 | E | Mixed D32 | NanoJEPA D64 | E − Mixed | E − Nano |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L0 Empty | 72 | 80 | 72 | 74,7 | 74,0 | 79,3 | +0,7 | −4,7 |
| L1 Maze | 78 | 80 | 78 | 78,7 | 87,3 | 88,7 | −8,7 | −10,0 |
| L2 Distractor | 36 | 48 | 42 | **42,0** | 40,0 | 30,0 | +2,0 | +12,0 |
| L3 Push | 48 | 48 | 38 | 44,7 | 30,0 | **93,3** | +14,7 | −48,7 |
| L4 Stochastic | 70 | 66 | 76 | 70,7 | 68,0 | 82,7 | +2,7 | −12,0 |
| L5 Wind | 56 | 54 | 54 | 54,7 | 72,0 | 72,0 | −17,3 | −17,3 |
| **Trung bình** | **60,0** | **62,7** | **60,0** | **60,9** | **61,9** | **74,3** | **−1,0** | **−13,4** |

Mỗi mô hình được chấm 900 lượt, gồm 300 bài khác nhau (50 bài/level) lặp lại cho ba seed train. E giải được 548 lượt, Mixed D32 giải được 557, NanoJEPA giải được 669. Các lượt lặp lại cùng bài có liên hệ với nhau.

- **L3** chiếm 73 trong 121 lượt chênh lệch giữa NanoJEPA và E. Trên năm level còn lại, E đạt 64,1% so với 70,5% của NanoJEPA. E tốt hơn Mixed D32 cũ ở cả ba seed của L3.
- **L2** là level duy nhất E vượt NanoJEPA về trung bình. Theo từng seed, E trừ NanoJEPA là −2, +18 và +20 điểm. Mixed D32 cũ cũng đạt 40%, nên lợi thế này chưa chứng minh được tác dụng riêng của độ cong.
- **L5** có chênh lệch bất lợi cho E ở cả ba seed so với cả hai đối chứng. Cùng kích thước với Mixed D32, E thu thêm 22 lượt thành công trên L3 nhưng mất 26 lượt trên L5.

## Hình học cuối epoch 30

Cột dấu dương đếm số block có độ cong dương trên tổng số 8 block, theo thứ tự seed 1/2/3. Cột max |κ| lấy trị tuyệt đối lớn nhất trong từng checkpoint rồi tính trung bình ba seed.

| Level | Số block dương | Max abs κ | Hạng hiệu dụng trên 32 chiều | MSE dự đoán / sao chép |
|---|---|---:|---:|---:|
| L0 | 4 / 4 / 4 | 0,01674 | 30,72 | 0,00065 |
| L1 | 4 / 4 / 4 | 0,02001 | 30,88 | 0,00074 |
| L2 | 4 / 4 / 4 | 0,02885 | 27,74 | 0,79621 |
| L3 | 4 / 4 / 4 | 0,01870 | 27,82 | 0,09875 |
| L4 | 5 / 5 / 5 | 0,03526 | 22,71 | 0,34228 |
| L5 | 5 / 4 / 5 | 0,03587 | 24,31 | 0,26428 |

Độ cong lớn nhất theo trị tuyệt đối của 18 checkpoint nằm trong khoảng 0,01595–0,03991. [E trên Push-T D64](../results_pusht_spread256/README.md) kết thúc ở 6,73 × 10⁻⁷. Ngoài môi trường, hai thí nghiệm khác cả độ rộng mạng, số chiều mỗi block và số lần cập nhật (6.210 với Grid9 và 48.030 với Push-T). Chưa thể quy riêng khác biệt này cho môi trường.

## Thiết lập và tái lập

Chỉ train mới E. Encoder hidden 128, predictor hidden 256, latent 32 chia thành 8 block × 4 chiều. Predictor học dịch chuyển, cập nhật bằng exponential map. LogDet có trọng số 0,025 và ridge 0,001. Spread có trọng số 1, độ cong học tự do với khởi tạo 4 âm và 4 dương. Mỗi checkpoint dùng 53.100 chuyển tiếp train, 207 lần cập nhật/epoch, batch 256, 30 epoch, AdamW, warmup 1 epoch, lịch cosine. Tổng thời gian train và planning tuần tự là 2 giờ 3 phút 3 giây trên GX10 có dùng chung GPU.

CleanJepa CEM dùng 200 mẫu, top 20, 5 vòng, horizon 8, ngân sách 25 bước, task seed 0, walk 12. Chi phí đích của E là bình phương khoảng cách geodesic đến latent đích ở cuối rollout. Đã đối chiếu phiên bản dữ liệu, tham số bài đánh giá, khoảng cách đích trung bình và kết quả policy ngẫu nhiên với số liệu cũ. Mixed D32 cùng kích thước có predictor và regularizer khác E. NanoJEPA D64 dùng mạng khoảng 4M tham số. Để tách đóng góp của hình học, đối chứng phù hợp là C phẳng D32 cùng số cập nhật.

Thư mục GX10 là `~/projects/mixedwm/nano/grid9E32.YsqaIwTS`. Mỗi thư mục `runs/l{level}_s{seed}/` lưu checkpoint `epoch30.pt`, log và kết quả planning. Trong workspace, mở ví dụ [cấu hình](l3_s1/config.json), [log](l3_s1/metrics.jsonl) và [50 kết quả L3 seed 1](l3_s1/planning.json).

Mã dùng [trainer](../toy/pusht_curvature.py), [adapter Grid9](../toy/grid9_spread.py), [hàng đợi](../toy/grid9_spread.sh) và [tổng hợp](summarize.py). Để chạy lại với các tệp đã lưu trên GX10, dùng thư mục đầu ra mới.

```bash
cd ~/projects/mixedwm/nano
old="$PWD/grid9E32.YsqaIwTS"
d=$(mktemp -d "$PWD/grid9E32.XXXXXXXX")
cp -R "$old/source" "$d/"
bash "$old/queue.sh" "$d" > "$d/queue.log" 2>&1
```
