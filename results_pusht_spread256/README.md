# Push-T trên GX10 · 30 epoch, batch 256

**A dự đoán khối T tốt hơn NanoJEPA gốc ở 5, 10 và 25 bước với probe MLP. NanoJEPA giữ lợi thế ở 100 bước.** MSE tác động ở CEM vòng 30 của hai mô hình gần bằng nhau. A dự đoán tốt hơn hướng đáp ứng với nhiễu nhỏ khi dùng BF16.

**E gần như phẳng ở epoch 30.** C và E đều cải thiện rõ so với batch 1.024, kể cả khi đọc latent bằng probe tuyến tính. So sánh E với C chưa cho thấy lợi ích nhất quán của độ cong.

![Ba phép đo so với NanoJEPA và diễn biến độ cong E](comparison.png)

[Hình vector](comparison.svg) · [So với NanoJEPA và batch 1.024](paired.json) · [So giữa A, C, E](physical.json) · [Validation](validation.json) · [Nhật ký chạy](queue.log)

## Điều kiện so sánh

Đã dùng lại checkpoint [NanoJEPA gốc](../results_pusht_physical/README.md) và train mới [A](A/config.json), [C](C/config.json), [E](E/config.json) từ seed 1. Cả bốn cùng backbone D64, 410.006 chuyển tiếp train, batch 256, 1.601 cập nhật/epoch, 48.030 cập nhật, warmup 1 epoch và lịch cosine 30 epoch. Dùng checkpoint cuối. Ba lượt mới chạy tuần tự trong 72 phút 25 giây, có thời gian dùng chung GPU với tác vụ khác.

| Nhánh | Predictor | Regularizer | Hình học |
|---|---|---|---|
| NanoJEPA | Dự đoán latent tiếp theo | SIGReg | Phẳng |
| A | Dự đoán dịch chuyển | SIGReg | Phẳng |
| C | Dự đoán dịch chuyển | LogDet | Phẳng |
| E | Dự đoán dịch chuyển | LogDet + Spread | 8 block học độ cong tự do |

Từng world model được đóng băng. Fit probe riêng trên cùng 100.000 ảnh train, MLP 4.000 bước và hồi quy tuyến tính. Cùng 1.389 episode expert, 256 trạng thái đầu simulator và 22.784 chuỗi đã lưu. Các bảng chính dùng MLP và BF16. Khoảng 95% dùng 2.000 lần bootstrap ghép cặp theo episode, chưa hiệu chỉnh nhiều phép so sánh. Chỉ có một seed train.

## 1. Rollout theo hành động expert

Năm cột đầu là sai số vị trí khối T theo pixel, đo bằng số bước môi trường. Hai cột cuối là sai số góc khối và vị trí tác nhân.

| Model | 5 bước ↓ | 10 bước ↓ | 25 bước ↓ | 50 bước ↓ | 100 bước ↓ | Góc ở 25 bước ↓ | Tác nhân ở 100 bước ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NanoJEPA | 2,74 | 3,45 | 6,85 | 14,42 | **26,12** | 4,53° | **13,60** |
| A | **2,14** | **2,95** | **6,33** | **14,16** | 27,96 | **3,90°** | 20,12 |
| C | 3,05 | 4,06 | 8,13 | 16,57 | 30,38 | 5,18° | 19,71 |
| E | 3,11 | 4,06 | 8,15 | 16,24 | 29,57 | 5,11° | 19,27 |

Ở 25 bước, A trừ NanoJEPA là −0,52 px [−0,76, −0,30] cho vị trí khối T và −0,62° [−0,95°, −0,32°] cho góc. Ở 50 bước, khoảng [−0,79, +0,29] px chứa 0. Đến 100 bước, A có lỗi vị trí khối cao hơn 1,84 px [+0,62, +3,09] và lỗi vị trí tác nhân cao hơn 6,52 px [+5,60, +7,39].

E trừ C là +0,02 px [−0,21, +0,27] ở 25 bước và −0,81 px [−2,01, +0,38] ở 100 bước. Cả hai khoảng đều chứa 0.

## 2. Tác động khi thay chuỗi hành động

Các chuỗi dài 25 bước, ghép cặp từ cùng điểm đầu. Đo MSE của chênh lệch trạng thái cuối sau khi chuẩn hóa theo ngưỡng Push-T. Có 30.720 cặp ngẫu nhiên và 14.336 cặp mỗi vòng CEM. Cosine khối T tính riêng từ vị trí và góc khối. Phương án CEM được lưu từ NanoJEPA và Mixed Running D64. Chưa đo tỷ lệ lập kế hoạch thành công.

| Model | MSE ngẫu nhiên ↓ | MSE CEM 10 ↓ | MSE CEM 30 ↓ | Cosine toàn trạng thái 30 ↑ | Cosine khối T 30 ↑ |
|---|---:|---:|---:|---:|---:|
| NanoJEPA | 2,585 | 4,855 | 1,787 | **0,805** | 0,541 |
| A | 2,526 | 4,862 | 1,786 | 0,793 | 0,547 |
| C | 2,906 | 5,043 | 1,847 | 0,791 | 0,521 |
| E | 2,726 | 4,981 | 1,820 | 0,788 | 0,523 |

Ở CEM 30, chênh lệch MSE A trừ NanoJEPA là −0,0011 [−0,0576, +0,0540]. Cosine toàn trạng thái thấp hơn 0,0121 [−0,0187, −0,0050]. Cosine khối T chênh +0,0068 [−0,0096, +0,0240]. E trừ C có MSE −0,0274 [−0,0704, +0,0169].

## 3. Độ nhạy với nhiễu hành động

Cosine giữa biến thiên dự đoán và biến thiên thật, 2.048 cặp mỗi mức nhiễu Gaussian σ tính theo độ lệch chuẩn hành động. Mỗi điểm đầu dùng lại tám hướng nhiễu.

| Model | σ = 0,01 ↑ | 0,03 ↑ | 0,1 ↑ | 0,3 ↑ | 1 ↑ |
|---|---:|---:|---:|---:|---:|
| NanoJEPA | 0,513 | 0,754 | **0,835** | **0,849** | **0,859** |
| A | **0,609** | **0,776** | 0,816 | 0,831 | 0,857 |
| C | 0,588 | 0,768 | 0,822 | 0,833 | 0,858 |
| E | 0,596 | 0,769 | 0,821 | 0,829 | 0,853 |

Ở σ = 0,01, A hơn NanoJEPA 0,096 [0,071, 0,122] theo cosine nhưng tỷ lệ biên độ RMS chỉ 0,487 so với 0,556 của NanoJEPA. Cả hai đều dự đoán biên độ nhỏ hơn thực tế. Ở σ = 0,1, cosine của A thấp hơn 0,019 [−0,030, −0,008]. Khi dùng predictor FP32 ở σ = 0,01, A/C/E đạt 0,811/0,816/0,818. So sánh ghép cặp với NanoJEPA dùng cùng bộ dự đoán BF16 gốc.

## Ảnh hưởng của batch và số cập nhật

Mỗi ô là [batch 1.024](../results_pusht_spread30/README.md) → batch 256. Cùng 30 epoch, số cập nhật tăng từ 12.000 lên 48.030. Thí nghiệm thay đổi đồng thời hai yếu tố này.

| Model | Khối T 25 bước (px) ↓ | Khối T 100 bước (px) ↓ | MSE CEM 30 ↓ | Cosine khối T CEM 30 ↑ | Cosine σ = 0,1 ↑ |
|---|---:|---:|---:|---:|---:|
| A | 7,82 → 6,33 | 33,09 → 27,96 | 2,545 → 1,786 | 0,377 → 0,547 | 0,689 → 0,816 |
| C | 14,57 → 8,13 | 42,77 → 30,38 | 3,231 → 1,847 | 0,239 → 0,521 | 0,653 → 0,822 |
| E | 13,96 → 8,15 | 42,35 → 29,57 | 3,193 → 1,820 | 0,225 → 0,523 | 0,651 → 0,821 |

Khoảng bootstrap 95% của cả 15 chênh lệch trong bảng đều loại 0. Riêng vị trí tác nhân ở 100 bước, C và E lại có lỗi cao hơn so với batch 1.024.

## Probe tuyến tính và độ cong

| Model | Khối T 25 bước (px) ↓ | Khối T 100 bước (px) ↓ | MSE CEM 30 ↓ | Cosine khối T CEM 30 ↑ | Cosine σ = 0,1 ↑ |
|---|---:|---:|---:|---:|---:|
| NanoJEPA | 33,14 | 35,45 | 2,405 | 0,394 | 0,742 |
| A | 36,30 | 43,29 | 2,514 | 0,415 | 0,721 |
| C | 20,91 | 31,21 | 2,155 | 0,489 | 0,769 |
| E | 20,64 | 30,60 | 2,139 | 0,491 | 0,770 |

Probe tuyến tính đọc vị trí khối T từ C và E tốt hơn từ NanoJEPA hoặc A. Ở 25 bước, khi mã hóa trực tiếp ảnh đích thật, sai số tuyến tính của NanoJEPA/A/C/E là 32,61/35,65/19,62/19,17 px. Với MLP, cùng phép đo cho 3,10/2,48/3,80/3,99 px. Kết quả rollout phụ thuộc cả khả năng giải mã lẫn khả năng dự đoán.

[E](E/metrics.jsonl) có độ cong lớn nhất theo trị tuyệt đối từ 0,030 lúc khởi tạo xuống 0,00400 tại epoch 5, 0,000185 tại epoch 10 và 6,73 × 10⁻⁷ tại epoch 30. Ở batch 1.024, con số cuối là 0,00930. Tổng biến dạng tuyệt đối ở batch 256 còn 6,48 × 10⁻⁷. E đã đi qua các trạng thái cong trong quá trình học, nên checkpoint gần phẳng vẫn có thể khác [C](C/metrics.jsonl). Lợi thế tuyến tính xuất hiện ở cả hai nhánh.

Trên 45.807 chuyển tiếp của 1.868 episode validation, tỷ lệ MSE dự đoán / sao chép lần lượt là 0,0416 với [A](A/metrics.jsonl), 0,0461 với C và 0,0466 với E. Đảo hành động tăng lỗi lần lượt 35,16, 30,08 và 29,85 lần.

## Tệp và tái lập

Trên GX10, thư mục gốc là `~/projects/mixedwm/nano/spread256.VSavcs5G`. Các checkpoint ở `runs/{A,C,E}/epoch30.pt`, dự đoán ở `results/{A,C,E}.npz`. Trong paired.json, `mlp.rollout_5.nano_A.block_px.delta` là A trừ NanoJEPA sau 25 bước và `E1024_E` là E batch 256 trừ E batch 1.024. Trong physical.json, `C_E` là E trừ C.

Các lệnh dưới dùng bản mã lưu trên GX10, chạy từ thư mục `~/projects/mixedwm/nano` và tạo thư mục mới. Bản trong repo gồm [train](../toy/pusht_spread_30.sh), [đánh giá](../toy/eval_pusht_spread_30.sh) và [so sánh](../toy/pusht_spread_physical.py). Tạo lại hình bằng [plot.py](plot.py).

```bash
set -e
old="$PWD/spread256.VSavcs5G"
d=$(mktemp -d "$PWD/spread256.XXXXXXXX")
s="$PWD/spread1024.d4D6WBao/source"
cp "$old/pusht_spread_physical.py" "$old/post.py" "$d/"
bash "$old/queue.sh" "$d" "$s" > "$d/queue.log" 2>&1
bash "$old/eval_pusht_spread_30.sh" "$d" "$s" "$PWD/curvature.gxsSnsGk/v2" \
    "$PWD/abcd.BMsTG3Kl/source" "$PWD/physical.afkpB3EC/results" 256 > "$d/eval.log" 2>&1
bash "$old/paired.sh" "$d" > "$d/paired.log" 2>&1
```
