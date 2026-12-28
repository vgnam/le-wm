# Thiết kế thí nghiệm Grid9 K=1 và K=2

Mỗi dòng của [runs.csv](runs.csv) ứng với một checkpoint riêng cho đúng một level và một seed. Không chuyển checkpoint L3 sang các level khác. Chỉ số chính là tỷ lệ thành công của planning vòng kín.

## Dữ liệu và huấn luyện

- Dùng sáu bộ Grid9 của CleanJepa. Mỗi level có 1.000 episode dài 60 ảnh, chia 900 train và 100 validation theo split seed 0. Kiểm tra revision, mean và độ lệch chuẩn của action khi nạp checkpoint. Revision từng level có trong [summary.json](summary.json).
- Ba seed train 1, 2, 3 cho mỗi cặp model và level. Mỗi epoch xáo trộn 53.100 chuyển tiếp, lấy 207 batch đầy đủ, batch 256, tổng 30 epoch và 6.210 lần cập nhật. AdamW, LR đỉnh 0,001, weight decay 0,05, một epoch warmup, cosine decay, BF16. Dùng checkpoint cuối cho mọi model.
- K=1 và K=2 dùng [encoder và predictor chung](../toy/grid9_general.py) với D32, encoder hidden 128. Predictor 83.313 tham số, self-attention bốn head, MLP chung, cổng theo hành động và cập nhật bằng exponential map. [Cấu trúc](../toy/general_product.py) có một thành phần rộng 32 khởi tạo phẳng hoặc hai thành phần rộng 16 khởi tạo độ cong −0,03 và +0,03. Độ cong được học trong cả hai cấu hình. Tổng số tham số là 1.302.610 và 1.302.611.
- [Huấn luyện K](../toy/grid9_product.py) dùng loss dự đoán tự hồi quy ở 1, 2, 4, 8 bước với hệ số tỉ lệ nghịch horizon. Dùng LogDet 0,025 và Spread 1 như lần chạy trước. Đọc cấu hình và kiểm tra backbone từ Mixed E tương ứng, khởi tạo mới toàn bộ trọng số.
- NanoJEPA dùng predictor MLP gốc, loss một bước và SIGReg 0,025 với 1.024 phép chiếu. D32 có hidden 128/256 và 1.302.784 tham số. D64 có hidden 512/1.024 và 4.007.488 tham số. Hai mô hình K và hai baseline khác nhau cả về kiến trúc và mục tiêu train.
- Đã huấn luyện mới 51 checkpoint trên GX10. Dùng lại 18 checkpoint NanoJEPA D64 đủ 30 epoch và ba checkpoint D32 của L3 seed 1 từ thí nghiệm trước. Chấm lại cả 72 checkpoint. Tệp [train.log](train.log) ghi thứ tự 51 lượt mới, [score.log](score.log) ghi quá trình chấm và lần thử lại khi khởi tạo CUDA cho K=1 L3 seed 1.

## Cùng planner

Dùng [GridCategorical](../toy/grid9_beam.py) và [DiscretePolicy](../toy/eval_grid9_beam.py) cho cả bốn model. Cấu hình này đã cho 48/50 với K=2 và NanoJEPA D64 ở L3 seed 1. Khóa cấu hình cho tất cả level. Không tối ưu riêng theo level.

1. Mỗi lần lập kế hoạch lấy 200 chuỗi dài 8 bước từ năm hành động rời rạc, giữ top 20, lặp năm vòng. Phân phối mới trộn 90% tần suất elite và 10% phân phối đều. Chọn hành động đầu theo phiếu của elite cuối, quan sát ảnh mới rồi lập lại kế hoạch. Ngân sách là 8.000 bước dự đoán mỗi quyết định.
2. Chấm bằng tổng bình phương khoảng cách tới latent đích ở cuối rollout. Mỗi thành phần có hệ số 1. Với K dùng geodesic của hình học đã học, với NanoJEPA dùng Euclidean. Không có head học trọng số theo mục tiêu, chuẩn hóa thang đo từng thành phần, bộ nhớ tránh lặp hay điều chỉnh theo lịch sử.
3. CleanJepa sinh 50 bài/level ở task seed 0. Walk 12, min_dist 4 ngoại trừ L3 là 2, tối đa 25 bước thực thi. Mỗi lần reset dùng seed động lực 1. CEM đặt lại seed 0. Đối chiếu mã SHA-256 của ảnh đầu, ảnh đích và ô đích trên 12 checkpoint mỗi level. Các policy có thể sinh ứng viên khác nhau khi các môi trường trong batch hoàn thành ở bước khác nhau.
4. L3 thành công khi khối tới ô đích. Các level khác yêu cầu agent tới ô đích. Báo cáo số bài thành công, số bước và khoảng cách Manhattan cuối, kể cả bài thất bại. Các số CEM liên tục từ những thí nghiệm trước không được gộp vào kết quả này.

## Tổng hợp và độ bất định

Mỗi ô của bảng chính là số lần thành công trên 150 lượt, tương ứng 50 bài giống nhau lặp với ba seed train. Mỗi model có 900 lượt trên 300 bài riêng biệt. Vì cùng mẫu số, trung bình sáu level bằng tỷ lệ trên 900 lượt. Đánh giá này đo kết quả khi train riêng từng level, chưa kiểm tra chuyển giao sang môi trường mới.

Khoảng 95% của chênh lệch tỷ lệ thành công dùng 10.000 lần bootstrap ghép cặp. Trong từng level, lấy lại 50 chỉ số bài có hoàn lại, giữ ba seed của một bài và tất cả model cùng nhau, sau đó lấy trung bình đều giữa các level. Các khoảng này phản ánh thay đổi bộ bài trong sáu level cố định. Chúng chưa bao quát bất định do seed huấn luyện, seed động lực mới hoặc việc K=1 và K=2 đã được chọn sau khi quan sát L3 seed 1. Báo thêm kết quả loại L3.

Đo phụ trên mỗi level dùng 5.200 đoạn validation dài tám bước có thể chồng lấn. Với từng model và seed, lấy căn bậc hai của tỷ số giữa tổng sai số bình phương của dự đoán và tổng sai số bình phương khi giữ latent đầu. Dùng metric riêng của model, sau đó lấy trung bình ba tỷ số đã lấy căn. Chỉ số này phản ánh sai số tương đối trong latent, không đo trực tiếp số ô lệch. Mã chấm lưu số liệu từng bài và các tổng sai số trong [eval/](eval/).

## Tái lập

Thư mục kết quả gốc trên GX10 là `~/projects/mixedwm/nano/gridK12.IZf4HLVB`. Các checkpoint mới ở `runs/{model}/{level}_s{seed}/`, các tệp JSON ghi đường dẫn nguồn từng checkpoint. Bản sao cục bộ [runs/](runs/) chứa 54 checkpoint D32 cùng log của cả 72 model. Checkpoint D64 gốc vẫn nằm trên GX10. Mã tổng hợp kiểm tra mã SHA-256 của các tệp đã lấy về.

Chạy từ thư mục nano trên GX10 với env.sh và dữ liệu đã cache. Cần có các thư mục gốc `runs`, `grid9E32.YsqaIwTS` và `generalL3.8H0iBjV4` dùng cho đối chứng và cấu hình train. Đặt biến SRC trỏ tới repo MixedWM trước khi chạy.

~~~bash
source env.sh
D=$(mktemp -d "$PWD/gridK12.XXXXXXXX")
mkdir -p "$D/source"
cp -R "$SRC/toy" "$D/source/"
bash "$D/source/toy/train_grid9_k12.sh" "$D" > "$D/train.log" 2>&1
bash "$D/source/toy/score_grid9_k12.sh" "$D" > "$D/score.log" 2>&1
"$PY" "$SRC/results_grid9_k12/collect.py" "$D"
"$PY" "$SRC/results_grid9_k12/compare.py" --root "$D" --archive-verified
~~~

Có thể khởi động script chấm khi script train đang chạy sau khi thư mục train_ok đã được tạo. Script chỉ chấm checkpoint khi có marker hoàn thành hoặc đã xác định là checkpoint dùng lại. Sau khi sao chép các tệp eval, giải nén runs.tar vào thư mục kết quả cục bộ. Từ repo, dùng Python có NumPy và Matplotlib.

~~~bash
python results_grid9_k12/compare.py
python results_grid9_k12/plot.py
~~~
