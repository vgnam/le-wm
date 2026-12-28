# Grid9 L3 Push · Số manifold và chất lượng planning

**K=2 đạt 44/50 với planner theo mục tiêu và CEM liên tục. K=2 đạt 48/50 khi dùng CEM rời rạc và cộng đều khoảng cách.** Với cùng latent 32, K=1 có sai số rollout 8 bước thấp nhất trong năm cấu hình. Độ cong của nó gần bằng 0.

![So sánh planning và sai số trên Grid9 L3](preview.png)

[Hình PDF](comparison.pdf) · [SVG](comparison.svg) · [PNG 300 dpi](comparison.png) · [Bảng số liệu](summary.json) · [Kiểm tra trọng số](checks.json) · [Phương pháp và tái lập](METHOD.md)

## Planning vòng kín

Cùng 50 bài, task seed 0, tối đa 25 bước, horizon 8, 200 mẫu, 20 elite và 5 vòng. **Một seed train duy nhất** cho từng mô hình, seed 1. Mỗi ô là số bài giải được trên 50. Các cột “đều” dùng tổng khoảng cách bình phương ban đầu, cột “chuẩn hóa” chia cho thang đo train rồi cộng đều. Cột “học” dùng cả chuẩn hóa và trọng số theo cặp ảnh đầu, đích. Các baseline giữ cách chấm gốc. Với K=1, ba cách chấm giống nhau.

| Model | Liên tục · đều | Liên tục · chuẩn hóa | Liên tục · học | Rời rạc · đều | Rời rạc · học |
|---|---:|---:|---:|---:|---:|
| [K=1](k1/epoch30.pt) | 42 | 42 | 42 | 46 | 46 |
| [K=2](k2/epoch30.pt) | 42 | 44 | **44** | **48** | 43 |
| [K=4](k4/epoch30.pt) | 33 | 31 | 35 | 42 | 39 |
| [K=8](k8/epoch30.pt) | 35 | 40 | 34 | 41 | 39 |
| [K=16](k16/epoch30.pt) | 32 | 32 | 35 | 38 | 37 |
| [Mixed E D32](../results_grid9_e32/l3_s1/planning.json) | 24 | — | — | 22 | — |
| [NanoJEPA D32](nano32/model.pt) | 27 | — | — | 28 | — |
| [NanoJEPA D64](../results_grid9_e32/references.json) | 47 | — | — | 48 | — |

**Đối chứng cùng quy mô.** Với CEM liên tục, [K=2](k2/epoch30.pt) cùng [planner đã học](k2/metric.pt) giải được 44 bài so với 27 bài của NanoJEPA D32 và 24 bài của Mixed E. Chênh lệch so với NanoJEPA D32 là +34 điểm phần trăm, khoảng bootstrap ghép cặp 95% từ +18 đến +50 điểm. So với NanoJEPA D64 có 4,01M tham số, chênh lệch là −6 điểm, khoảng từ −16 đến +2 điểm. Các khoảng này chỉ phản ánh biến thiên giữa bài, chưa phản ánh biến thiên giữa seed hoặc việc lựa chọn K.

**Predictor.** Đối chứng sát nhất là [predictor cũ có tám MLP riêng](../results_grid9_l3_product/README.md) ở cùng K=8, seed 1, loss nhiều bước, cùng encoder và CEM liên tục cộng đều. Predictor mới đạt 35/50 so với 21/50, giải thêm 16 bài và mất 2 bài. Chênh lệch +28 điểm phần trăm, khoảng bootstrap ghép cặp 95% theo bài từ +14 đến +42 điểm. Sai số sau 8 bước giảm từ 38,2% xuống 30,1%. Hai predictor còn khác cách biểu diễn token, kích thước MLP và hàm cổng, nên chưa tách riêng tác dụng của chia sẻ tham số.

**Planner.** Trên K=2, học trọng số tăng 2 bài so với cộng đều ban đầu trong CEM liên tục. Khoảng bootstrap 95% cho chênh lệch từ −6 đến +14 điểm phần trăm. So với chỉ chuẩn hóa, planner học trọng số giải thêm 2 và mất 2, tổng bằng nhau. Với CEM rời rạc, cả bốn cấu hình nhiều thành phần đều có số bài giải được thấp hơn khi học trọng số. K=2 giảm từ 48 xuống 43. Cần phân biệt mục tiêu học khớp ảnh cuối với yêu cầu chỉ đưa khối đến đúng ô.

**Độ cong.** K=1 khởi tạo phẳng và kết thúc với κ xấp xỉ −3,3 × 10⁻¹⁰. K=2 học được hai độ cong −0,0197 và +0,0185. K=2 dùng được cả hai dấu, nhưng việc tăng K đồng thời giảm số chiều mỗi thành phần. Để kết luận mixed curvature có lợi riêng cần train lại K=2 phẳng với cùng predictor, loss và planner, sau đó lặp thêm seed.

## Chất lượng dự đoán và representation

Lỗi probe là khoảng cách Manhattan trung bình theo ô trên 5.900 ảnh validation, với hồi quy tuyến tính fit từ tập train. Các cột phần trăm là RMSE trong latent so với giữ nguyên ảnh đầu, thấp hơn tốt hơn. 5.200 đoạn chứa 345 trường hợp đẩy ngay bước đầu. Mỗi mô hình dùng hệ tọa độ và thang đo riêng.

| Mô hình | Probe ↓ | 1 bước | 2 bước | 4 bước | 8 bước | Đẩy ngay bước 1 |
|---|---:|---:|---:|---:|---:|---:|
| K=1 | 0,345 | 17,4% | 17,1% | 17,5% | 18,8% | 10,8% |
| K=2 | 0,379 | 19,5% | 19,4% | 19,8% | 21,2% | 15,4% |
| K=4 | 0,579 | 21,6% | 22,0% | 23,2% | 26,8% | 18,6% |
| K=8 | 0,689 | 24,2% | 24,6% | 26,4% | 30,1% | 21,0% |
| K=16 | 0,604 | 25,2% | 25,8% | 27,3% | 31,2% | 25,4% |
| Mixed E D32 | 0,637 | 31,1% | 33,4% | 38,7% | 50,1% | 40,0% |
| NanoJEPA D32 | 1,672 | 46,8% | 48,9% | 53,7% | 64,8% | 43,0% |
| NanoJEPA D64 | 1,726 | 21,5% | 22,1% | 24,2% | 31,5% | 13,4% |

## Xếp hạng chuỗi hành động

Đánh giá 400 chuỗi cố định trên mỗi bài ở lần lập kế hoạch đầu tiên. Trong mỗi ô, số bên trái dùng action CEM liên tục và số bên phải dùng action đã chuyển thành bước rời rạc thực thi được. Với năm K mới, bảng dùng trọng số theo mục tiêu. Top 1 đến đích là kỳ vọng trên 49 tập có phương án đúng tại bước 8. Đây là chẩn đoán trên cùng tập ứng viên, khác với tỷ lệ giải bài vòng kín.

| Mô hình | Spearman ↑ | Recall@20 ↑ | Regret theo ô ↓ | Top 1 đến đích ↑ |
|---|---:|---:|---:|---:|
| K=1 | 0,123 / 0,612 | 8,2% / 47,9% | 1,64 / 0,12 | 20,4% / 91,8% |
| K=2 | 0,148 / 0,537 | 11,4% / 44,1% | 1,40 / 0,20 | 26,5% / 85,7% |
| K=4 | 0,128 / 0,429 | 7,9% / 31,8% | 1,44 / 0,56 | 28,6% / 73,5% |
| K=8 | 0,131 / 0,444 | 9,1% / 31,2% | 1,44 / 0,54 | 24,5% / 67,3% |
| K=16 | 0,118 / 0,382 | 9,0% / 27,9% | 1,46 / 0,70 | 32,7% / 63,3% |
| Mixed E D32 | 0,015 / 0,146 | 6,1% / 11,2% | 1,54 / 1,42 | 10,2% / 22,4% |
| NanoJEPA D32 | 0,108 / 0,247 | 7,9% / 14,6% | 1,66 / 1,22 | 16,3% / 36,7% |
| NanoJEPA D64 | 0,231 / 0,500 | 11,8% / 41,8% | 1,36 / 0,12 | 28,6% / 91,8% |

## Planner dùng các thành phần như thế nào?

K hiệu dụng là trung bình của nghịch đảo tổng bình phương trọng số trên 50 truy vấn đầu. Trọng số lớn nhất là trung bình của giá trị lớn nhất theo từng truy vấn. Việc đặt gần hết trọng số vào một thành phần có thể bỏ qua tín hiệu hữu ích từ các thành phần còn lại. Đây là giả thuyết cần kiểm tra tiếp.

| K | K hiệu dụng | Trọng số lớn nhất | Cổng predictor bằng 0 ở bước đầu |
|---:|---:|---:|---:|
| 1 | 1,00 | 100,0% | 9,4% |
| 2 | 1,04 | 98,1% | 8,9% |
| 4 | 1,37 | 84,6% | 6,5% |
| 8 | 2,70 | 56,0% | 8,0% |
| 16 | 4,29 | 44,6% | 5,5% |

Đã tính lại trọng số từ checkpoint trên đúng 50 cặp latent mỗi K. Các thống kê cổng được tính bằng FP32 trên 5.200 trạng thái đầu validation. Mỗi checkpoint có tệp metric.pt cùng thư mục. Trọng số planner cho K lớn hơn 1 được học trong 30 epoch riêng sau khi đóng băng world model, dùng 46.800 cửa sổ train và không dùng tọa độ khối. K=1 bỏ qua bước này.

Mã nguồn gồm [predictor và metric](../toy/general_product.py), [huấn luyện world model](../toy/grid9_general.py), [huấn luyện planner](../toy/general_planning.py), [đánh giá CEM liên tục](../toy/eval_general_l3.py), [đối chứng chuẩn hóa](../toy/eval_general_scale.py), [CEM rời rạc](../toy/eval_general_discrete.py), [NanoJEPA D32](../toy/eval_nano32.py) và [kiểm thử](../tests/test_general_product.py).
