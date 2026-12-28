# Push-T trên GX10 · A, C, E, F sau 30 epoch

**Với probe MLP, A dự đoán vị trí khối T tốt nhất ở cả năm mốc, dự đoán tác động lên khối tốt nhất ở CEM vòng 30 và có cosine cao nhất ở cả năm mức nhiễu.** E dự đoán vị trí tác nhân tốt hơn A ở các mốc dài. Với probe tuyến tính, thứ tự thay đổi rõ rệt.

**E giữ được hình học hai dấu. F hội tụ gần phẳng.** So với C phẳng, E giảm sai số vị trí khối T ở 25 bước và sai số góc ở 100 bước với MLP. Chưa có lợi thế nhất quán trên cả ba phép đo. Ở 100 bước, [pilot 3 epoch](../results_pusht_spread/RESULTS.md) từng cho E lợi thế 15,80 px so với A. Sau 30 epoch, A dẫn E 9,25 px.

![Chênh lệch so với C và diễn biến trong 30 epoch](comparison.png)

[Hình vector](comparison.svg) · [Ba phép đo, cả hai probe và khoảng tin cậy](physical.json) · [Validation](validation.json) · [Thời gian trên GX10](queue.log)

## Thiết kế so sánh

Cùng backbone NanoJEPA D64, predictor dự đoán dịch chuyển, 8 block × 8 chiều, seed 1, batch 1.024, 400 cập nhật mỗi epoch. A là đối chứng phẳng trong họ predictor này. NanoJEPA nguyên bản dự đoán trực tiếp latent kế tiếp. C là đối chứng phẳng phù hợp để đánh giá E và F vì cùng LogDet và Spread bằng 0 khi mọi block phẳng.

Cả bốn nhánh khởi tạo lại và dùng warmup 1 epoch cùng lịch cosine 30 epoch. Pilot dùng lịch 3 epoch riêng. Đã đối chiếu từng cấu hình với pilot, chỉ thay số epoch và đường dẫn đầu ra. Mỗi nhánh có 12.000 cập nhật. Chốt checkpoint epoch 30 cho tất cả. Tổng thời gian chạy tuần tự 61 phút 37 giây, sau đó đánh giá mất 54 giây.

| Nhánh | Cấu hình | Thời gian chạy | MSE dự đoán / sao chép ↓ | Lỗi khi đảo action / lỗi gốc | Hạng hiệu dụng |
|---|---|---:|---:|---:|---:|
| [A](A/config.json) | SIGReg phẳng | 11′13″ | **0,0547** | 23,89 | 63,58 |
| [C](C/config.json) | LogDet phẳng | 8′10″ | 0,0741 | 13,32 | 61,67 |
| [E](E/config.json) | LogDet + Spread tự do | 21′09″ | 0,0758 | 12,67 | 61,69 |
| [F](F/config.json) | Như E, tổng độ cong bằng 0 | 21′05″ | 0,0747 | 13,14 | 61,60 |

Kiểm tra lại 45.807 chuyển tiếp thuộc 1.868 episode. Không ghi nhận cắt vector đích. Với E, MSE sao chép theo geodesic bằng 99,90% MSE sao chép trong tiếp tuyến. Mỗi probe được fit riêng trên cùng 100.000 ảnh train với world model đã đóng băng. MLP học 4.000 bước. Các bảng chính dùng MLP, BF16. Khoảng 95% dùng 2.000 lần bootstrap ghép cặp theo episode, có điều kiện trên một seed train và chưa hiệu chỉnh nhiều so sánh.

## 1. Sai số rollout trên 1.389 episode expert

Mỗi bước mô hình tương ứng 5 bước môi trường. Năm cột đầu là sai số vị trí khối T theo pixel. Hai cột cuối đo riêng hướng khối và vị trí tác nhân.

| Nhánh | 5 bước ↓ | 10 bước ↓ | 25 bước ↓ | 50 bước ↓ | 100 bước ↓ | Góc ở 100 bước ↓ | Tác nhân ở 100 bước ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | **2,92** | **3,89** | **7,82** | **16,55** | **33,09** | **26,53°** | 28,43 |
| C | 6,58 | 8,21 | 14,57 | 27,49 | 42,77 | 30,40° | 14,74 |
| E | 6,46 | 8,08 | 13,96 | 26,81 | 42,35 | 27,47° | **14,44** |
| F | 6,58 | 7,95 | 14,56 | 28,08 | 43,01 | 30,83° | 14,96 |

- **E so với C.** Ở 25 bước, sai số vị trí khối T giảm 0,61 px, khoảng 95% của E trừ C là [−1,05, −0,18]. Ở 100 bước, chênh lệch vị trí −0,43 px [−1,74, +0,96] chưa rõ, còn góc giảm 2,93° [−4,54°, −1,32°].
- **E so với A.** Ở 100 bước, E sai nhiều hơn 9,25 px [7,44, 11,18] cho khối T nhưng ít hơn 13,99 px [−15,19, −12,90] cho tác nhân. Chênh lệch góc +0,94° [−1,20°, +3,02°] chưa rõ.

### Phụ thuộc vào cách đọc latent

Sai số vị trí khối T ở 25 bước, đơn vị px. Cột ảnh đích thật dùng encoder trực tiếp trên ảnh tương lai, bỏ qua predictor.

| Nhánh | MLP từ ảnh thật | MLP từ rollout | Tuyến tính từ ảnh thật | Tuyến tính từ rollout |
|---|---:|---:|---:|---:|
| A | 3,60 | 7,82 | 102,71 | 102,97 |
| C | 10,06 | 14,57 | 35,00 | 35,91 |
| E | 10,00 | 13,96 | 34,99 | 35,93 |
| F | 9,86 | 14,56 | 35,72 | 36,55 |

Probe tuyến tính khó đọc vị trí khối từ A ngay cả trên ảnh thật. Trung vị lỗi rollout tuyến tính của A là 99,73 px, nên trung bình lớn không chỉ do vài ngoại lệ. Với MLP, A có lợi thế rõ ngay trên ảnh thật. Kết quả rollout phản ánh cả khả năng giải mã và dự đoán. Không thể trừ trực tiếp hai sai số để tách lỗi dynamics.

## 2. Dự đoán tác động khi đổi chuỗi hành động

Cùng 256 điểm đầu và 22.784 chuỗi trong [bộ dữ liệu simulator đã lưu](../results_pusht_physical/README.md). So sánh chênh lệch trạng thái cuối của hai chuỗi dài 25 bước từ cùng điểm đầu. Có 30.720 cặp ngẫu nhiên và 14.336 cặp cho mỗi vòng CEM. Hai cột cuối là sai số theo pixel của chênh lệch vị trí do đổi hành động tại vòng 30.

| Nhánh | MSE ngẫu nhiên ↓ | MSE CEM 10 ↓ | MSE CEM 30 ↓ | Cosine toàn trạng thái 30 ↑ | Cosine khối T 30 ↑ | Khối T ↓ | Tác nhân ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | **5,374** | **7,995** | **2,545** | **0,679** | **0,377** | **14,59** | 13,05 |
| C | 6,198 | 9,363 | 3,231 | 0,649 | 0,239 | 17,65 | 7,27 |
| E | 6,244 | 9,210 | 3,193 | 0,654 | 0,225 | 17,52 | 7,30 |
| F | 6,861 | 9,708 | 3,409 | 0,638 | 0,215 | 18,35 | **7,20** |

Ở CEM 30, E trừ C có MSE −0,039 [−0,275, +0,211] và cosine khối T −0,014 [−0,037, +0,010]. So với A, E có MSE cao hơn 0,647 [0,362, 0,967] và cosine khối T thấp hơn 0,152 [−0,182, −0,121]. Với probe tuyến tính, MSE của A, C, E, F lần lượt là 3,802, 2,276, 2,323 và 2,305. Các phương án CEM dùng lại từ NanoJEPA và Mixed Running D64, không đo tỷ lệ thành công khi lập kế hoạch của bốn mô hình mới.

## 3. Độ nhạy với nhiễu hành động

Cosine giữa biến thiên dự đoán và biến thiên thật khi thêm nhiễu Gaussian vào chuỗi expert, càng cao càng tốt. Mỗi σ có 2.048 cặp. Cùng tám hướng nhiễu cho mỗi episode. Cột cuối chuyển predictor sang FP32 cho cùng đầu vào đã mã hóa.

| Nhánh | σ = 0,01 | 0,03 | 0,1 | 0,3 | 1 | 0,01 FP32 |
|---|---:|---:|---:|---:|---:|---:|
| A | **0,466** | **0,640** | **0,689** | **0,708** | **0,747** | **0,677** |
| C | 0,400 | 0,580 | 0,653 | 0,671 | 0,706 | 0,653 |
| E | 0,422 | 0,588 | 0,651 | 0,671 | 0,704 | 0,653 |
| F | 0,402 | 0,582 | 0,641 | 0,657 | 0,692 | 0,641 |

Ở σ = 0,01, E có tỷ lệ biên độ RMS gần 1 nhất (0,923 so với A 0,605, C 1,819 và F 1,222). Chênh lệch cosine E trừ C là +0,021 [−0,002, +0,047] với BF16 và −0,001 [−0,017, +0,017] với FP32. Riêng cosine khối T ở FP32, A đạt 0,460 so với E 0,283.

## Hình học và giới hạn kết luận

- [E](E/metrics.jsonl) giữ dấu khởi tạo ở cả 8 block tại mọi mốc epoch. Độ cong cuối là −0,009303, −0,004909, −0,001670, −0,000224, +0,000446, +0,002024, +0,004268 và +0,008545. Tổng biến dạng tuyệt đối 0,006728, phần mất cân bằng 0,0000486. Thí nghiệm cho thấy duy trì hai dấu từ khởi tạo hai dấu.
- [F](F/metrics.jsonl) cùng khởi tạo với E. Độ cong lớn nhất theo trị tuyệt đối giảm từ 0,030 xuống 0,0000749 ở epoch 5 và 5,74 × 10⁻⁷ ở epoch 30. Tổng biến dạng tuyệt đối còn 5,00 × 10⁻⁷. F đã trải qua các epoch đầu có độ cong, nên quá trình học vẫn khác [C](C/metrics.jsonl).
- Push-T và backbone giống nhau ở bốn nhánh. Để kiểm tra vai trò của môi trường hoặc kiến trúc, trước hết nên lặp lại với nhiều seed rồi thay từng yếu tố trong khi giữ các yếu tố còn lại cố định. Với ngân sách hiện tại, ưu tiên [A](A/metrics.jsonl) cho dự đoán khối T bằng MLP và dùng cặp C–E để kiểm tra tác dụng của hình học.

## Đối chiếu với NanoJEPA gốc

[Kết quả ghép cặp với NanoJEPA](nano_paired.json) dùng lại dự đoán từ [benchmark gốc](../results_pusht_physical/README.md) và bốn checkpoint trên cùng các episode, chuỗi hành động và trạng thái đích. Mỗi delta là nhánh mới trừ NanoJEPA. Các bảng dưới dùng probe MLP và BF16.

| Checkpoint | Khối T 25 bước (px) ↓ | Khối T 100 bước (px) ↓ | MSE tác động CEM 30 ↓ | Cosine khối T CEM 30 ↑ | Cosine toàn trạng thái σ = 0,01 ↑ | σ = 0,1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| NanoJEPA | **6,85** | **26,12** | **1,787** | **0,541** | **0,513** | **0,835** |
| A | 7,82 | 33,09 | 2,545 | 0,377 | 0,466 | 0,689 |
| C | 14,57 | 42,77 | 3,231 | 0,239 | 0,400 | 0,653 |
| E | 13,96 | 42,35 | 3,193 | 0,225 | 0,422 | 0,651 |
| F | 14,56 | 43,01 | 3,409 | 0,215 | 0,402 | 0,641 |

Ở 100 bước, sai số vị trí khối T của A cao hơn NanoJEPA 6,97 px, khoảng bootstrap 95% [5,53, 8,45]. E cao hơn 16,23 px [14,34, 18,09]. Tuy nhiên, ở CEM 30, E dự đoán chênh lệch vị trí tác nhân tốt hơn NanoJEPA, 7,30 so với 8,38 px, chênh lệch −1,08 px [−1,39, −0,79]. Với probe tuyến tính, E cũng có cosine toàn trạng thái ở σ = 0,01 cao hơn NanoJEPA, 0,585 so với 0,420.

**Giới hạn quan trọng.** Cùng seed 1, D64, 30 epoch, nhưng NanoJEPA gốc dùng batch 256 với 48.030 cập nhật và dự đoán trực tiếp latent tiếp theo. A/C/E/F dùng batch 1.024 với 12.000 cập nhật và dự đoán dịch chuyển. Muốn kiểm tra riêng tác dụng của predictor cần thêm NanoJEPA gốc ở batch 1.024. Muốn kiểm tra hình học trên cùng lịch train nên so E với C.

## Tái lập

Thư mục trên GX10 là `~/projects/mixedwm/nano/spread30.UIeL44b6`. Các checkpoint ở `runs/{A,C,E,F}/epoch30.pt`. Mảng dự đoán theo episode nằm tại `results/{A,C,E,F}.npz`. Tệp [physical.json](physical.json) lưu chênh lệch dưới dạng nhánh thứ hai trừ nhánh thứ nhất, ví dụ `mlp.rollout_5.C_E.block_px` là E trừ C ở 25 bước môi trường.

Từ thư mục `~/projects/mixedwm/nano` trên GX10 có thể chạy lại vào thư mục mới, sử dụng [script train](../toy/pusht_spread_30.sh), [script đánh giá](../toy/eval_pusht_spread_30.sh) và [ba phép đo](../toy/pusht_spread_physical.py) đã lưu trên máy.

```bash
set -e
old="$PWD/spread30.UIeL44b6"
d=$(mktemp -d "$PWD/spread30.XXXXXXXX")
s="$PWD/spread1024.d4D6WBao/source"
cp "$old/pusht_spread_physical.py" "$d/"
bash "$old/queue.sh" "$d" "$s" > "$d/queue.log" 2>&1
bash "$old/eval_pusht_spread_30.sh" "$d" "$s" "$PWD/curvature.gxsSnsGk/v2" \
    "$PWD/abcd.BMsTG3Kl/source" "$PWD/physical.afkpB3EC/results" > "$d/eval.log" 2>&1
```

Tạo lại hình từ thư mục gốc của repo bằng `python toy/plot_pusht_spread.py results_pusht_spread30 results_pusht_spread30/comparison`.
