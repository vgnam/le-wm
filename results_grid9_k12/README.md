# Grid9 · K=1 và K=2 so với NanoJEPA trên sáu level

**K=2 giải được 560/900 lượt (62,2%), K=1 giải được 556/900 (61,8%).** NanoJEPA 1,3M giải được 495/900 (55,0%), bản 4M giải được 533/900 (59,2%). K=2 hơn K=1 bốn lượt. Chênh lệch phụ thuộc vào level và seed huấn luyện.

![Điểm planning theo level và biến thiên qua ba seed](preview.png)

[Biểu đồ PDF](grid9.pdf) · [SVG](grid9.svg) · [PNG 300 dpi](grid9.png) · [Bảng 72 lượt chạy](runs.csv) · [Tổng hợp và khoảng bất định](summary.json) · [Phương pháp và cách tái lập](METHOD.md)

## Planning vòng kín

Mỗi model được train riêng trên từng level với ba seed 1, 2, 3. Dùng cùng 50 bài mỗi level ở task seed 0, tối đa 25 bước, CEM rời rạc 200 mẫu × 5 vòng, 20 elite, horizon 8, trọng số bằng nhau. Mỗi hàng level gồm 150 lượt cho từng model. Số in đậm chỉ giá trị quan sát cao nhất.

| Level | K=1 · 1,3M | K=2 · 1,3M | NanoJEPA 1,3M | NanoJEPA 4M |
|---|---:|---:|---:|---:|
| L0 Empty | **70,7%** | 56,7% | 55,3% | 46,0% |
| L1 Maze | **66,0%** | 65,3% | 64,7% | 57,3% |
| L2 Distractor | 35,3% | **45,3%** | 26,0% | 29,3% |
| L3 Push | 92,7% | 94,7% | 56,0% | **95,3%** |
| L4 Stochastic | 33,3% | 42,7% | 60,0% | **60,7%** |
| L5 Wind | **72,7%** | 68,7% | 68,0% | 66,7% |
| **Cả 6 level** | 61,8% | **62,2%** | 55,0% | 59,2% |
| Không tính L3 | 55,6% | **55,7%** | 54,8% | 52,0% |

**L3 Push.** K=2 và NanoJEPA 4M cùng đạt 48/50 ở seed 1, tái hiện đúng từng bài trong lần thử trước. Qua ba seed, K=2 đạt 142/150 và NanoJEPA 4M đạt 143/150. K=2 hơn NanoJEPA 1,3M 58 lượt trên L3. Trong 65 lượt chênh lệch giữa hai model trên toàn bộ Grid9, 58 đến từ L3.

**Các level còn lại.** K=2 hơn NanoJEPA 4M 16 điểm phần trăm ở L2 Distractor và kém 18 điểm ở L4 Stochastic. K=1 dẫn đầu ở L0, L1 và L5. Nếu loại L3, K=1 giải được 417/750 và K=2 giải được 418/750. Hai cấu hình được chọn sau khi xem kết quả L3 seed 1, nên so sánh loại L3 là một kiểm tra hữu ích.

## Chênh lệch ghép cặp

Đơn vị là điểm phần trăm. Khoảng bootstrap ghép cặp 95% lấy mẫu lại bài trong từng level, giữ ba seed của một bài cùng nhau. Các khoảng phản ánh bất định theo bộ bài, chưa bao quát seed train mới, biến thiên môi trường mới hoặc điều chỉnh kiểm định nhiều so sánh.

| So sánh | Chênh lệch | Khoảng 95% · 6 level | Chênh lệch bỏ L3 |
|---|---:|---:|---:|
| K=2 − K=1 | +0,4 | [−3,2 đến +4,2] | +0,1 |
| K=1 − Nano 1,3M | +6,8 | [+2,3 đến +11,2] | +0,8 |
| K=2 − Nano 1,3M | +7,2 | [+2,7 đến +11,7] | +0,9 |
| K=1 − Nano 4M | +2,6 | [−1,8 đến +6,9] | +3,6 |
| K=2 − Nano 4M | +3,0 | [−1,3 đến +7,3] | +3,7 |

Tính cả sáu level, cả hai cấu hình K đều có khoảng chênh lệch dương so với NanoJEPA cùng quy mô. Khi bỏ L3, khoảng chênh lệch của K=2 so với NanoJEPA 1,3M là [−4,1 đến +5,9] điểm. Với NanoJEPA 4M, khoảng cho cả sáu level vẫn chứa 0.

## Số bài giải được ở từng seed

Các ô lần lượt ghi seed 1 / 2 / 3. Mẫu số là 50 mỗi level và 300 cho hàng cuối.

| Level | K=1 | K=2 | NanoJEPA 1,3M | NanoJEPA 4M |
|---|---:|---:|---:|---:|
| L0 Empty | 32 / 37 / 37 | 31 / 29 / 25 | 24 / 35 / 24 | 24 / 24 / 21 |
| L1 Maze | 36 / 38 / 25 | 41 / 30 / 27 | 36 / 30 / 31 | 26 / 24 / 36 |
| L2 Distractor | 15 / 22 / 16 | 25 / 22 / 21 | 13 / 15 / 11 | 18 / 14 / 12 |
| L3 Push | 46 / 46 / 47 | 48 / 49 / 45 | 28 / 27 / 29 | 48 / 46 / 49 |
| L4 Stochastic | 14 / 18 / 18 | 26 / 16 / 22 | 28 / 25 / 37 | 30 / 32 / 29 |
| L5 Wind | 33 / 40 / 36 | 30 / 34 / 39 | 30 / 38 / 34 | 34 / 31 / 35 |
| **Tổng** | 176 / 201 / 179 | 201 / 180 / 179 | 159 / 170 / 166 | 180 / 171 / 182 |

Ở seed 1, K=2 giải thêm 25 bài so với K=1. Ở seed 2, K=1 giải thêm 21 bài. Hai cấu hình bằng nhau ở seed 3. Chưa đủ bằng chứng để chọn một K thắng ổn định.

## Sai số rollout tám bước

RMSE tương đối so với giữ nguyên latent đầu, thấp hơn tốt hơn. Mỗi model dùng khoảng cách trong latent của mình, với 5.200 đoạn validation mỗi level và seed. Đây là chỉ số phụ, không cùng đơn vị với sai số vị trí vật lý.

| Level | K=1 | K=2 | NanoJEPA 1,3M | NanoJEPA 4M |
|---|---:|---:|---:|---:|
| L0 Empty | 1,1% | 1,3% | 3,5% | 1,9% |
| L1 Maze | 1,0% | 1,6% | 3,1% | 1,8% |
| L2 Distractor | 38,1% | 42,1% | 92,3% | 91,4% |
| L3 Push | 18,9% | 22,0% | 65,2% | 32,2% |
| L4 Stochastic | 68,1% | 67,7% | 70,7% | 70,7% |
| L5 Wind | 64,0% | 64,1% | 78,5% | 78,1% |
| Trung bình | 31,9% | 33,1% | 52,2% | 46,0% |

K=1 có sai số trung bình thấp hơn K=2. Ở L2, K=1 cũng có lỗi rollout thấp hơn nhưng tỷ lệ giải bài thấp hơn K=2 tới 10 điểm. Ở L4, cả hai bản K có lỗi rollout nhỏ hơn hai bản NanoJEPA nhưng kết quả planning kém hơn.

## Hàm ý cho mixed curvature

Cả 18 checkpoint K=2 đều giữ một độ cong âm và một dương. K=1 vẫn gần phẳng, với trị tuyệt đối độ cong tối đa dưới 4 × 10⁻⁸. K=1 và K=2 đồng thời thay đổi số token, chiều của từng thành phần và ảnh hưởng của Spread. So sánh này chưa cô lập lợi ích riêng của độ cong. Đối chứng trực tiếp nhất là giữ nguyên K=2, đặt cả hai độ cong bằng 0 trong khi train và giữ nguyên predictor, loss, planner.

## Dữ liệu và mã

Đã xác minh 30 epoch, batch 256, 6.210 cập nhật, hình dạng backbone, dữ liệu và action normalization cho đủ 72 checkpoint. Mức 1,3M dùng latent 32, NanoJEPA 4M dùng latent 64. Mỗi level có cùng mã kiểm tra ảnh đầu, ảnh đích và ô đích giữa các model và seed. Cả bốn kết quả L3 seed 1 khớp từng bài với [thí nghiệm trước](../results_grid9_l3_general/README.md).

- [K=1](runs/k1/) · [K=2](runs/k2/) · [NanoJEPA D32](runs/nano32/) · [Log NanoJEPA D64](runs/nano64/)
- [Dữ liệu từng bài](eval/) · [Log train](train.log) · [Log chấm điểm](score.log) · [Kiểm tra trên GX10](aggregate.log)
- [Train](../toy/train_grid9_k12.sh) · [Đánh giá](../toy/grid9_k12_eval.py) · [Tổng hợp](compare.py) · [Vẽ hình](plot.py)
