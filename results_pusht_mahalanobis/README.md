# Push-T Goal 25 · Mahalanobis theo sai số dự đoán

**Mixed Running D64 đạt 108/200 với cả Euclidean và Mahalanobis ở cấu hình chính.** Hai cấu hình phụ cũng không vượt Euclidean trên 200 task kiểm tra thêm. Giữ Euclidean làm mặc định.

## Thiết kế

GX10, GB10, checkpoint seed huấn luyện 1, không cập nhật trọng số hay chiếu PCA. CEM chạy 30 vòng, 300 phương án, top 30, horizon 5, block 5, budget 50 bước. Thay duy nhất chi phí đích bằng dᵀ(M + λI)⁻¹d với d là chênh lệch giữa latent dự đoán cuối và goal. M = trung bình eeᵀ, e là sai số rollout 5 bước trên 40.000 cửa sổ expert thuộc tập train, chưa trừ trung bình. Dùng Cholesky để tính chi phí. Đặt λ = r × tr(M)/64, chọn trước r = 0,1 cho so sánh chính, kiểm tra độ nhạy với 0,01 và 1.

## So sánh theo task

[Lượt đầu](seed42.json) dùng đúng 50 task seed 42 đã chạy A/B/C/D. Mỗi encoder có ma trận M riêng. Đã loại episode đánh giá khỏi mẫu tính M.

| Checkpoint | Euclidean | r = 0,1 | r = 0,01 | r = 1 |
|---|---:|---:|---:|---:|
| Mixed Running D64 | 52% | 52% | 58% | 60% |
| NanoJEPA SIGReg | 92% | 88% | 86% | 80% |

[Lượt kiểm tra thêm](validation.json) chỉ dùng Mixed Running. Chọn bốn seed đầu từ 43 sao cho 250 episode của cả hai lượt đều khác nhau. Trước khi chạy bốn seed, ước lượng lại M một lần từ 40.000 cửa sổ train sau khi loại cả 250 episode. Mỗi seed quyết định cả task và mẫu ngẫu nhiên CEM. Không dùng thành công hay thất bại để chọn seed.

| Seed | Euclidean | r = 0,1 | r = 0,01 | r = 1 |
|---|---:|---:|---:|---:|
| 43 | 52% | 54% | 56% | 50% |
| 46 | 58% | 48% | 50% | 52% |
| 47 | 48% | 58% | 50% | 48% |
| 52 | 58% | 56% | 56% | 56% |
| Tổng | 108/200 | 108/200 | 106/200 | 103/200 |

| Chi phí | Thành công | Thắng / thua so với Euclidean | McNemar exact hai phía | ms/lần lập kế hoạch |
|---|---:|---:|---:|---:|
| Euclidean | 54% | — | — | 231,8 |
| r = 0,1 | 54% | 14 / 14 | 1,000 | 238,1 |
| r = 0,01 | 53% | 15 / 17 | 0,860 | 223,7 |
| r = 1 | 51,5% | 11 / 16 | 0,442 | 225,6 |

Độ trễ theo batch đang hoạt động, không tính ước lượng M. Các p-value dùng các cặp bất đồng gộp trên bốn seed, chưa điều chỉnh đa kiểm định. Các seed này chỉ thay đổi đánh giá, không đo biến thiên giữa các checkpoint huấn luyện.

## Xếp hạng trên cùng phương án

[Chẩn đoán seed 42](ranking.json) dùng lần lập kế hoạch đầu của Mixed Euclidean, phát lại 32 phương án đầu trong 300 mẫu ở mỗi vòng 1, 10, 30 cho 50 task. Tổng cộng 4.800 chuỗi. Cả hai mô hình cùng chấm những chuỗi này. Khoảng cách trạng thái sau 25 bước là tổng bình phương sai lệch vị trí của tác nhân và khối T chia cho 20², cộng bình phương sai lệch góc tuần hoàn chia cho (π/9)². Chỉ dùng trạng thái simulator trong chẩn đoán.

| Mô hình và chi phí | Spearman vòng 1 | Vòng 10 | Vòng 30 | Recall top 3 vòng 30 | Regret trung bình vòng 30 ↓ |
|---|---:|---:|---:|---:|---:|
| Mixed Euclidean | 0,824 | 0,543 | 0,320 | 9,3% | 6,14 |
| Mixed r = 0,1 | 0,834 | 0,570 | 0,358 | 11,3% | 6,15 |
| NanoJEPA Euclidean | 0,791 | 0,627 | 0,549 | 28,7% | 3,67 |
| NanoJEPA r = 0,1 | 0,879 | 0,660 | 0,561 | 26,0% | 3,64 |

Recall là tỷ lệ trùng giữa hai nhóm 3 phương án tốt nhất trong 32. Chọn ngẫu nhiên có kỳ vọng 3/32 = 9,375%. Regret là chi phí trạng thái của phương án được xếp đầu trừ chi phí thấp nhất trong 32 phương án. Đây là phép đo thăm dò trên một tập con của CEM. CEM thực thi trung bình của nhóm elite và có thể đạt goal trước bước cuối. Các chỉ số này không đo trực tiếp success rate.

## Tái lập trên GX10

Trong thư mục `~/projects/mixedwm/nano`, các lượt chạy nằm ở `mahalanobis.xJxdaelr` và `mahalanobis.SWkQUZ6N`. Mỗi thư mục lưu mã đã chạy, log, hàng calibration và ma trận M. Chẩn đoán nằm trong `mahalanobis.xJxdaelr/ranking.uks643LO`. Phiên bản [script hiện tại](../toy/pusht_mahalanobis.py) lưu kết quả từng seed dưới trường runs, kể cả khi chỉ chạy seed 42. JSON lượt đầu giữ nguyên định dạng cũ với trường arms.

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
ref="$PWD/abcd.BMsTG3Kl"
export PYTHONPATH="$PWD/mahalanobis.SWkQUZ6N:$ref/diagnostic.4uVtu232:$ref/source:$PYTHONPATH"
dest=$(mktemp -d "$PWD/mahalanobis.XXXXXXXX")
script="$PWD/mahalanobis.SWkQUZ6N/pusht_mahalanobis.py"
"$PY" "$script" --reference "$ref/summary.json" --out "$dest/initial"
"$PY" "$script" --reference "$ref/summary.json" --validation --out "$dest/validation"
"$PY" mahalanobis.xJxdaelr/ranking.uks643LO/pusht_metric_ranking.py --folder "$dest/initial" --out "$dest/ranking.json"
```
