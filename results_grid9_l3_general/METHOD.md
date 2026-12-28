# Giao thức Grid9 L3 Push với số manifold thay đổi

## Mô hình

[GeneralGrid](../toy/grid9_general.py) giữ encoder NanoJEPA của Mixed E, bốn lớp convolution, độ rộng hidden 128 và D32. Thí nghiệm này chọn trước K và chia đều 32 chiều. Lớp [hình học](../toy/general_product.py) trong workspace còn hỗ trợ danh sách độ rộng khác nhau như 8, 8, 16. Nhánh có padding này chỉ được kiểm thử cục bộ. Số manifold và số chiều từng manifold không được học tự động.

| K | Chiều mỗi thành phần | Tham số world model | Tham số planner được học thêm |
|---:|---:|---:|---:|
| 1 | 32 | 1.302.610 | 0 |
| 2 | 16 | 1.302.611 | 2.752 |
| 4 | 8 | 1.302.613 | 2.752 |
| 8 | 4 | 1.302.617 | 2.752 |
| 16 | 2 | 1.302.625 | 2.752 |

Mỗi thành phần có $\kappa_i = 0{,}1 \tanh(r_i)$ học độc lập. Khởi tạo từ −0,03 đến +0,03 cách đều khi K lớn hơn 1. K=1 khởi tạo ở 0 và vẫn cho phép gradient. Spread phạt trị tuyệt đối của tổng sai lệch có dấu, nên trường hợp một thành phần thiếu khả năng bù trừ giữa các độ cong. So sánh K thay đổi cả độ rộng thành phần, số token và ảnh hưởng của regularizer.

**Predictor dùng chung 83.313 tham số.** Với mỗi thành phần, đặt tọa độ và log map tại gốc vào đúng các cột của latent D32, che các cột khác bằng 0. Ghép action chuẩn hóa, độ cong, hệ số tỉ lệ metric và tỉ lệ số chiều. Chiếu token về 64 chiều. Self-attention 4 head chạy trong không gian đặc trưng chung, MLP dùng chung có độ rộng 224 và 184. Mỗi token ghi vận tốc vào các cột của mình qua cổng $g_i=\mathrm{clip}(1{,}2\sigma(l_i)-0{,}1,0,1)$. Exp map cập nhật ở từng điểm hiện tại. Giữ được vận tốc đúng bằng 0 mà không ép số thành phần hoạt động cố định. Đây là phép chọn theo biên độ, các token vẫn được tính đầy đủ. Thí nghiệm không dùng parallel transport hoặc planner phân cấp.

**Train.** Mỗi K khởi tạo mới với seed 1. Cùng 900 episode train và 100 episode validation theo bản dữ liệu 626782d8c441abb42b3b3b93e0603a96e24d137b. Giữ [loss rollout và regularizer của lần thử predictor trước](../results_grid9_l3_product/METHOD.md), BF16, AdamW, LR đỉnh 0,001, warmup một epoch, cosine decay. Batch 256, 207 cập nhật mỗi epoch, 30 epoch. Cùng số thứ tự xáo trộn theo seed, bỏ batch cuối thiếu. Không chọn checkpoint bằng điểm test.

## Planner

[Trọng số theo mục tiêu](../toy/general_planning.py) được học sau khi đóng băng world model ở epoch 30. Mỗi lần lập kế hoạch, toàn bộ ứng viên dùng chung một vector tính từ quan sát hiện tại và ảnh đích.

$$
J(\hat z_8\mid z_0,z_g)=\sum_i w_i(z_0,z_g)\frac{d_{\kappa_i}^2(\hat z_{8,i},z_{g,i})}{s_i^2}.
$$

- Thang đo $s_i^2$ là trung bình bình phương khoảng cách giữa các ảnh đầu train ghép ngẫu nhiên. K=1 giữ nguyên thang đo 1 vì nhân toàn bộ cost với cùng một hằng số dương không đổi thứ tự.
- MLP chia sẻ 32 → 16 nhận log map của ảnh đầu và ảnh đích, log của 1 cộng khoảng cách bình phương chuẩn hóa, độ cong và hai moment bậc hai. Softmax trên K tạo trọng số. K=1 luôn có trọng số 1, bỏ qua quá trình học này.
- Với K lớn hơn 1, lấy 46.800 cửa sổ train dài 8 bước. Ghép mỗi chuỗi với tối đa 16 mẫu rút có hoàn lại từ các chuỗi có cùng ảnh đầu theo từng byte. Ảnh đích là ảnh cuối của chuỗi gốc. Bỏ các mẫu thay thế có cùng ảnh cuối, và bỏ truy vấn không còn mẫu âm. Dùng softplus của chênh lệch cost dương trừ âm chia 0,05. Cost tính trên kết quả predictor đã đóng băng. Mỗi truy vấn tính trung bình trên các mẫu âm hợp lệ, rồi lấy trung bình batch. AdamW, LR 0,001, batch 256, 30 epoch riêng cho head. Không dùng tọa độ, điều kiện thành công hoặc simulator trong loss. Việc tìm đúng **ảnh cuối** có thể ưu tiên vị trí agent, trong khi nhiệm vụ chỉ cần khối đến đích.
- Đối chứng không chuẩn hóa dùng tổng bình phương geodesic gốc. Đối chứng chỉ chuẩn hóa đặt mọi $w_i=1/K$ với cùng thang đo học từ train. Các phép so sánh dùng cùng checkpoint.

## Đánh giá

Mỗi phương án chạy trên cùng 50 bài seed 0, walk 12, min_dist 2, tối đa 25 bước thực thi. Thành công khi khối tới ô đích ở bất kỳ bước nào. Cả hai planner dùng horizon 8, 200 chuỗi, 5 vòng, 20 elite, 8.000 bước dự đoán mỗi quyết định. CEM liên tục là giao thức CleanJepa gốc. CEM rời rạc lấy mẫu từ năm hành động thực thi được, trộn 10% phân phối đều, chọn hành động đầu bằng phiếu của elite cuối. Không bật bộ nhớ hoặc trọng số thích ứng theo lịch sử. Hai planner khác cả cách lấy mẫu và cách chọn hành động.

[Mixed E](../results_grid9_e32/l3_s1/planning.json) và [NanoJEPA D64](../results_grid9_e32/references.json) dùng lại các phép đo liên tục và mảng đánh giá seed 1 đã lưu. Đã xác nhận SHA-256 của hai checkpoint trên GX10. CEM rời rạc được chạy lại cho cả hai. NanoJEPA D32 dùng công thức NanoJEPA gốc với SIGReg 0,025, chiều ẩn 128/256, D32 và cùng 30 epoch, batch 256. Hai bản NanoJEPA và Mixed E học một bước. Bản mới học nhiều bước, nên chênh lệch với E có thể do cả kiến trúc và mục tiêu huấn luyện.

- **Linear probe** hồi quy tuyến tính từ latent ảnh thật sang vị trí khối. Fit trên 51.196 ảnh train sau khi loại các trạng thái trùng ảnh đầu hoặc ảnh đích bộ đề, đo sai số Manhattan trên 5.900 ảnh validation. Tọa độ chỉ dùng cho chẩn đoán.
- **Rollout** dùng 5.200 đoạn validation có thể chồng lấn, trong đó 345 đoạn có đẩy ngay bước đầu. Tại mỗi horizon, chia tổng bình phương khoảng cách dự đoán tới ảnh thật cho tổng bình phương khoảng cách giữ nguyên latent đầu tới ảnh thật rồi lấy căn. Mỗi model dùng metric riêng. Giá trị này không trực tiếp cho biết lỗi vị trí theo ô.
- **Xếp hạng** chấm cùng 400 chuỗi cho mỗi bài ở lần lập kế hoạch đầu, lấy từ CEM của E và NanoJEPA D64. Đối chiếu số ô từ khối tới đích sau 8 bước. Các mảng gồm action liên tục, action rời rạc thực thi và ảnh cuối thật. Trung bình trên từng bài rồi lấy trung bình 50 bài, phá hòa theo kỳ vọng đồng đều. 49/50 tập ứng viên có phương án đến đích ở bước 8. Các tập này không đo khả năng tự sinh ứng viên.
- **Độ bất định** bootstrap ghép cặp 10.000 lần theo 50 bài hoặc 100 episode. Khoảng 95% chỉ phản ánh lấy mẫu lại dữ liệu đánh giá. Chỉ có một seed train, chưa hiệu chỉnh việc so sánh nhiều K.

## Chạy lại

Thư mục trên GX10 là ~/projects/mixedwm/nano/generalL3.8H0iBjV4. Giữ mã nguồn ở source/toy, các checkpoint ở runs/k*/l3_s1 và baseline bổ sung ở nano32. Chạy từ thư mục nano với đường dẫn đến repo MixedWM và các checkpoint, bộ đề, tập phương án cố định có sẵn.

~~~bash
bash /path/to/le-wm/toy/run_grid9_general.sh /path/to/le-wm
~~~

Trong thư mục kết quả cục bộ, k*/ chứa các tệp từ runs/k*/l3_s1, gồm epoch30.pt, metric.pt, metrics.jsonl, config.json, calibration.json, planning.json, equal.json, normalized.json, eval.json, eval.npz và queries.npz. Tái tạo các bảng, kiểm tra và hình từ thư mục gốc workspace bằng các lệnh sau.

~~~bash
python results_grid9_l3_general/compare.py
python results_grid9_l3_general/check_weights.py
python results_grid9_l3_general/plot.py
python -m pytest -q tests
~~~

Mã cục bộ đọc được cả checkpoint chia đều được tạo trước khi bổ sung tùy chọn widths. Checkpoint planner lưu mã SHA-256 của world model tương ứng. [Kiểm tra lại trọng số](check_weights.py) sử dụng đúng 50 cặp latent do planner encode trên GX10 vì sai số làm tròn BF16 có thể thay đổi khi đổi kích thước batch.
