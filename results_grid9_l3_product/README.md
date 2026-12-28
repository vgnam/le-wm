# Grid9 L3 Push · Predictor riêng cho từng block của Mixed E

**Sai số rollout 8 bước giảm 23,9% tương đối so với E. Hai bản Mixed cùng giải được 67/150 lượt với CEM gốc.** Khi khối được đẩy ngay bước đầu, sai số của bản mới cao hơn E ở cả ba seed. NanoJEPA D64 vẫn dẫn đầu về planning.

![So sánh dự đoán và planning qua ba seed](preview.png)

[Hình PDF](comparison.pdf) · [SVG](comparison.svg) · [PNG 300 dpi](comparison.png) · [Bảng số liệu](summary.json) · [Thiết kế và tái lập](METHOD.md) · [Mảng đánh giá](eval/)

## Thiết lập và planning

Train mới trên GX10 với ba seed, mỗi seed 30 epoch, batch 256, 6.210 lần cập nhật. Predictor mới có 83.488 tham số, tổng mô hình 1.302.792, bằng E. Giữ nguyên kiến trúc encoder, latent D32, LogDet và Spread. Thay MLP chung bằng attention 4 head giữa 8 block, mỗi block có MLP và cổng riêng nhận thông tin hành động, tọa độ tiếp tuyến và độ cong. Train toàn bộ model từ đầu với loss ở 1, 2, 4, 8 bước. Cả kiến trúc predictor và loss đã thay đổi nên chưa thể tách riêng tác dụng từng phần.

| Model | Seed 1 | Seed 2 | Seed 3 | Thành công | L1 cuối ↓ |
|---|---:|---:|---:|---:|---:|
| Mixed E D32 | 24/50 | 24/50 | 19/50 | 44,7% | 1,13 ô |
| Predictor mới D32 | 21/50 | 26/50 | 20/50 | 44,7% | 1,04 ô |
| NanoJEPA D64 | 47/50 | 46/50 | 47/50 | 93,3% | 0,10 ô |

Cùng 50 bài qua ba seed. Bản mới giải được 27 lượt mà E thất bại và thất bại ở 27 lượt mà E giải được. Khoảng bootstrap 95% cho chênh lệch thành công mới trừ E là [−11,3, +10,7] điểm phần trăm. Hai tỷ lệ quan sát bằng nhau chưa chứng minh hai planner tương đương. Cả ba đều dùng CleanJepa CEM liên tục với 200 mẫu, top 20, 5 vòng, horizon 8, 25 bước. Planning của E và NanoJEPA lấy từ kết quả gốc trên cùng giao thức. NanoJEPA có 4,01M tham số và D64.

## Sai số dự đoán

Mỗi tỷ lệ là RMSE so với giữ nguyên latent đầu, tính trong không gian của từng checkpoint rồi lấy trung bình ba seed. Càng thấp càng tốt. Dùng 5.200 đoạn validation có thể chồng lấn trong 100 episode. Nhóm có đẩy chứa 345 đoạn ở bước 1 và 1.708 đoạn ở bước 8, do đó đường theo horizon của nhóm này thay đổi cả thành phần mẫu.

| Tập đoạn và model | 1 bước | 2 bước | 4 bước | 8 bước |
|---|---:|---:|---:|---:|
| Toàn bộ · E | 31,1% | 33,5% | 38,8% | 50,0% |
| Toàn bộ · mới | 29,6% | 30,6% | 33,4% | 38,0% |
| Toàn bộ · NanoJEPA | 21,6% | 22,2% | 24,5% | 32,2% |
| Có đẩy · E | 39,2% | 39,3% | 43,8% | 52,5% |
| Có đẩy · mới | 52,9% | 47,4% | 45,8% | 46,6% |
| Có đẩy · NanoJEPA | 13,6% | 16,2% | 21,0% | 30,3% |
| Chưa đẩy · E | 29,1% | 31,0% | 34,9% | 46,5% |
| Chưa đẩy · mới | 26,9% | 26,9% | 28,2% | 30,6% |
| Chưa đẩy · NanoJEPA | 24,2% | 25,8% | 28,0% | 35,7% |

Chênh lệch toàn tập ở bước 8 giữa bản mới và E là −11,95 điểm phần trăm, khoảng 95% [−13,99, −9,92]. Khi đẩy ngay bước đầu, dự đoán gần latent ảnh sau đẩy hơn latent ảnh đầu ở 80,9% lượt với bản mới, 90,9% với E và 100% với NanoJEPA. Đây là kiểm tra tương đối giữa hai latent, chưa đủ để suy ra khối đã được dự đoán đúng ô.

## Thông tin vị trí và xếp hạng

| Đo lường | Mixed E | Predictor mới | NanoJEPA |
|---|---:|---:|---:|
| Lỗi linear probe vị trí khối trên 5.900 ảnh thật ↓ | 0,612 ô | 0,894 ô | 1,851 ô |
| Lỗi cùng probe trên rollout 8 bước ↓ | 0,945 ô | 1,099 ô | 1,908 ô |
| Láng giềng cùng ô khối trong top 10 ↑ | 75,1% | 74,4% | 88,4% |
| Spearman với action CEM ↑ | 0,016 | 0,074 | 0,215 |
| Recall@20 với action CEM ↑ | 5,41% | 6,88% | 10,99% |
| Regret của lựa chọn đầu bảng với action CEM ↓ | 1,607 ô | 1,667 ô | 1,280 ô |
| Spearman với bước rời rạc thực thi ↑ | 0,153 | 0,200 | 0,486 |
| Spearman khi dùng ảnh cuối thật ↑ | 0,588 | 0,529 | 0,603 |

Trên tập 400 chuỗi cố định cho mỗi bài và seed, Spearman khi dùng action CEM tăng 0,058 so với E, khoảng 95% [+0,030, +0,089]. Regret tăng 0,060 ô, khoảng [−0,153, +0,267]. Xếp hạng toàn tập tốt hơn chưa đem lại bằng chứng chọn được chuỗi đầu bảng tốt hơn. Tập chuỗi được lấy từ hai baseline cũ. CEM vòng kín tự sinh các phương án riêng.

## Độ nhạy với hình học

| Can thiệp khi suy luận, giữ nguyên encoder và cách chấm | E · lỗi 8 bước | Mới · lỗi 8 bước |
|---|---:|---:|
| Đầy đủ | 49,96% | 38,01% |
| Thay Exp Map bằng phép cộng | 49,97% | 38,04% |
| Thay Exp Map và đặt độ cong trong đầu vào predictor về 0 | — | 39,49% |

Cả ba checkpoint mới có 4 độ cong âm và 4 dương. Việc xóa đặc trưng độ cong khỏi predictor làm sai số thay đổi nhiều hơn việc thay riêng Exp Map. Đây là kiểm tra độ nhạy trên model đã train. Giá trị độ cong còn có thể đóng vai trò nhận diện block, nên chưa chứng minh được lợi ích riêng của mixed curvature.

**Thí nghiệm nên làm tiếp** là giữ predictor mới và cùng tổng số cập nhật, so sánh lấy mẫu thông thường với lấy mẫu tăng tỷ lệ các chuyển tiếp có đẩy từ tập train. Nếu dùng nhãn khối để xác định chuyển tiếp, cần báo cáo đó là thí nghiệm có giám sát bổ sung. Đánh giá cả lỗi khi đẩy bước đầu và thành công vòng kín.

## Tệp đã lưu

| Seed | Checkpoint | Log huấn luyện | Planning |
|---|---|---|---|
| 1 | [epoch30.pt](l3_s1/epoch30.pt) | [30 epoch](l3_s1/metrics.jsonl) | [50 bài](l3_s1/planning.json) |
| 2 | [epoch30.pt](l3_s2/epoch30.pt) | [30 epoch](l3_s2/metrics.jsonl) | [50 bài](l3_s2/planning.json) |
| 3 | [epoch30.pt](l3_s3/epoch30.pt) | [30 epoch](l3_s3/metrics.jsonl) | [50 bài](l3_s3/planning.json) |

Mã nguồn gồm [predictor](../toy/product_predictor.py), [train và planning](../toy/grid9_product.py), [đánh giá các checkpoint](../toy/eval_product_l3.py), [kiểm thử](../tests/test_product_predictor.py) và [tổng hợp](compare.py).
