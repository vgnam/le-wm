# Predictor và planner dùng chung hình học trên L3 Push

**Giả thuyết.** Nếu predictor giữ nguyên phần latent biểu diễn cấu hình vật thể khi agent chỉ di chuyển, planner có thể tìm tư thế cần để đẩy mà không làm trôi dự đoán vị trí khối. Kiểm tra riêng xem độ cong học được có giúp ích thêm so với cùng kiến trúc phẳng hay không. Đây là đề xuất chưa huấn luyện.

## Ba kiểm tra trên checkpoint đã có

Có thể chạy lại bằng lệnh sau từ thư mục gốc, chỉ cần NumPy và các mảng đánh giá đã lưu.

~~~sh
python results_grid9_l3_product/audit_planning.py
~~~

**Chọn phương án tốt nhất.** Dùng lại [400 chuỗi cố định](results_grid9_l3_product/METHOD.md) ở vòng lập kế hoạch đầu tiên của từng bài và seed. Mỗi lượt có 200 chuỗi từ Mixed E, 200 từ NanoJEPA. Trong 150 lượt có 140 lượt chứa ít nhất một chuỗi đưa khối tới đích đúng ở bước 8. Đếm số lần chuỗi có cost thấp nhất làm được việc đó, lấy kỳ vọng khi hòa điểm. Cùng một hàng luôn dùng cùng cách chấm điểm cuối, chỉ thay cách có được latent cuối.

| Checkpoint | Dự đoán từ action CEM liên tục | Dự đoán từ action rời rạc | Encode ảnh cuối thật |
|---|---:|---:|---:|
| Mixed E D32 | 19/140 | 31/140 | 127/140 |
| Mixed với ProductPredictor D32 | 21/140 | 40/140 | 128/140 |
| NanoJEPA D64 | 41/140 | 124/140 | 136/140 |

Ảnh cuối thật cần simulator, chỉ dùng để chẩn đoán. Kết quả chưa đo khả năng tự sinh phương án hoặc thành công vòng kín. Tập phương án phụ thuộc hai baseline. 50 bài được lặp ở ba seed. NanoJEPA có 4,01M tham số so với 1,30M của hai bản Mixed.

**Độ nhạy từng thành phần.** Trong 1.703 trạng thái validation phân biệt, ghép 1.312 cặp cùng vị trí agent và khối cách nhau một ô, 2.201 cặp cùng vị trí khối và agent cách nhau một ô. Chia trung bình bình phương khoảng cách geodesic nhóm đầu cho nhóm sau ở từng thành phần. Tỷ số trên 8 thành phần × 3 seed của ProductPredictor nằm trong khoảng 4,53–27,72, của E là 14,87–21,23. Các cặp ảnh có thể không nối được bằng một hành động. Đây là độ nhạy theo metric trên các cặp quan sát, chưa đo lượng thông tin giải mã được hoặc chứng minh các thành phần dư thừa.

**Thử hành động ngược.** Gộp các cửa sổ validation chồng lấn thành 3.713 bộ phân biệt (trạng thái, hành động, trạng thái sau). Với mỗi hành động làm ảnh đổi, chọn hành động ngược theo số lần quan sát thấy đi về trong một bước nhiều nhất. Tra cứu từ ảnh sau xem hành động ngược có đưa về đúng ảnh đầu hay không. Từ 2.957 bộ làm thay đổi trạng thái, 1.744 quay lại được và không có cú đẩy nào, 101 không quay lại được và cả 101 đều là cú đẩy, 1.112 thiếu thông tin gồm 91 cú đẩy. Như vậy nhận ra 101/192 cú đẩy phân biệt. Đây là kiểm tra nội bộ trên [ID trạng thái tạo từ tọa độ validation](results_grid9_l3_latents/extract.py), không phải kết quả của bộ phân loại trên dữ liệu mới. Khi train phải dựng lại quan hệ bằng so khớp ảnh train, kiểm tra tính xác định và báo độ phủ. Với ảnh nhiễu hoặc thế giới có trạng thái ẩn, phép thử này cần đánh giá lại.

## Kiến trúc đề xuất

### 1. Học hai quan hệ trên cùng một tích không gian

Giữ encoder NanoJEPA của E, D32 và tám thành phần bốn chiều. Khởi đầu bằng hai nhóm bốn thành phần, mỗi nhóm gồm cả độ cong khởi tạo âm và dương, mỗi $\kappa_i$ vẫn được học tự do. Cách chia 4 + 4 là giả định thiết kế ban đầu. Hai nhóm nhận cùng ảnh và có thể đọc thông tin của nhau. Không gán ý nghĩa cho dấu của độ cong.

- **P, tư thế và đường đi.** Khoảng cách $D_P$ học xấp xỉ số bước trên các đường ngắn mà mỗi cạnh đã được xác nhận đi về được bằng một bước ngược. Khi khối đứng yên, agent đi vòng sang mặt khác cần làm $P$ thay đổi.
- **C, cấu hình.** Giảm $D_C$ trên các cạnh đi về được. Dùng margin để tách hai đầu của một thay đổi đã quan sát thấy không đảo được ngay. Gộp các đỉnh nối nhau bởi các cạnh hai chiều đã kiểm chứng. Trên đồ thị các cụm này, khớp $D_C$ với số lần đổi cụm trên đường ngắn cục bộ sau khi bỏ hướng. Chỉ dùng cặp có đường quan sát được. Việc thiếu cạnh có thể chia nhỏ một cấu hình, nên không coi hai cụm khác nhau là âm mặc định.

Với $G$ là P hoặc C, dùng $D_G^2(x,y)=\sum_{i\in G}d_{\kappa_i}^2(x_i,y_i)/s_i^2$. Ước lượng thang đo $s_i$ từ tập train, chặn dưới và dừng gradient. Khớp khoảng cách với độ dài đường bằng Huber có một hệ số tỉ lệ dương cho mỗi nhóm. Giữ chiều cạnh khi lập kế hoạch vì geodesic đối xứng không thể biểu diễn chi phí đi và về khác nhau. Ý tưởng khớp hình học với quan hệ trên đồ thị đến từ [Gu và cộng sự](https://openreview.net/pdf?id=HJxeWnCcF7). Cách tách hai quan hệ là giả thuyết cho bài này.

### 2. Predictor cập nhật có chọn lọc

Mạng $q(m\mid P,C,a)$ nhận cả hai nhóm và một trong năm hành động rời rạc. Nó chọn một trong ba kiểu thay đổi.

| Kiểu | P | C |
|---|---|---|
| Ảnh đứng yên | Sao chép | Sao chép |
| Đi và có thể quay lại ngay | Cập nhật | Sao chép chính xác |
| Thay đổi không đảo được ngay | Cập nhật | Cập nhật |

Phân nhánh cứng giữ nguyên C trong cả đoạn đi vòng. Khi thiếu chắc chắn, planner giữ hai giả thuyết riêng. Mỗi nhánh chỉ đọc các thành phần cần cho hành động bằng cách chọn top-k có cân bằng tải, lấy cảm hứng từ [Switch Spaces](https://arxiv.org/abs/2102.08688). Mặt nạ ghi theo bảng là ràng buộc độc lập với việc chọn đầu vào.

Để độ cong tham gia trực tiếp vào dự đoán, mỗi thành phần được cập nhật có một tập nhỏ điểm neo học được $p_{ir}$ và vector dịch chuyển $u_{ir}^{m,a}$ tại điểm neo. Điểm neo là tham số, không lưu ảnh train. Chọn trọng số $\alpha_{ir}$ bằng softmax của độ tương thích theo ngữ cảnh và số hạng $-d_{\kappa_i}^2(z_i,p_{ir})/\tau_i$. Khi đó

$$
\hat z_i^{m}=\operatorname{Exp}^{\kappa_i}_{z_i}\left(
 \sum_r \alpha_{ir}\operatorname{PT}^{\kappa_i}_{p_{ir}\to z_i}u_{ir}^{m,a}
\right).
$$

Vận chuyển song song đưa các vector ở các điểm neo về cùng không gian tiếp tuyến tại vị trí hiện tại trước khi cộng. Chỉ vận chuyển trong cùng thành phần, dùng đường geodesic ngắn duy nhất và loại neo sát điểm đối cực. [Curve Your Attention](https://arxiv.org/pdf/2309.04082#page=5) đưa query và key về cùng gốc trong một head. Ở đây đề xuất vận chuyển **dịch chuyển của hành động** tới trạng thái cần dự đoán. Kiểm tra giới hạn phẳng, bảo toàn độ dài và tính ổn định gradient.

Dùng loss rollout ở 1, 2, 4, 8 bước của [bản hiện tại](results_grid9_l3_product/METHOD.md), thêm loss khớp đồ thị, phân loại có mặt nạ và phân biệt các kết quả của nhiều hành động quan sát từ cùng ảnh đầu. Với mẫu chưa biết kiểu, bỏ loss phân loại, dùng $-\log\sum_m q_m\exp(-D^2(\hat z^m,z')/\tau)$ cho bước đơn. Ở nhiều bước có thể giữ một số nhánh xác suất cao và tính loss trên các nhánh đó. Gộp các ảnh kết quả trùng nhau làm đáp án đúng. Kiểm soát việc co cụm của mỗi nhóm bằng regularizer và đo hạng hiệu dụng.

### 3. Planner tìm những lần cần đổi cấu hình

Xây đồ thị trực tuyến từ dự đoán, không tra đường đi bằng ID ảnh hoặc tọa độ thật. Một nút giữ cấu hình C và nhiều tư thế P có thể đi vào. Cùng vị trí khối nhưng ở hai mặt khác nhau có thể dẫn tới hai hành động khả thi khác nhau.

1. Từ quan sát hiện tại, mở rộng các bước đi có thể đảo lại trong cùng C. Dùng $D_P$ để phát hiện tư thế đã thăm trong cùng cấu hình, giữ đường ngắn và đa dạng. Không loại đường vòng chỉ vì khoảng cách tới ảnh đích chưa giảm.
2. Khi một hành động có xác suất đổi C cao, lưu một cạnh có hướng chứa cả đường tới tư thế chuẩn bị, hành động, tư thế sau và cấu hình mới. Chia ngân sách cho nhánh ít chắc chắn để tránh bỏ sót lần đẩy cần thiết.
3. Ưu tiên đường theo tổng số bước đã dùng, phạt $-\lambda\sum_t\log q_t(m_t)$ và ước lượng còn lại $\beta D_C(C,C_g)$. Đây là heuristic, không bảo đảm tối ưu. Chỉ so C với đích trên L3 vì nhiệm vụ chỉ yêu cầu khối đúng ô. Thi hành bước đầu, cập nhật bằng ảnh thật rồi lập lại kế hoạch. Lưu hành động đã thử ở cùng trạng thái để giảm lặp.

[Search on the Replay Buffer](https://arxiv.org/abs/1906.05253) gợi ý phân rã đường dài qua các mục tiêu trung gian. Ở đây mục tiêu trung gian là tư thế trước lần đổi cấu hình, còn cạnh được sinh từ predictor. Giới hạn ban đầu là 8 bước nhìn trước, tối đa 8.000 lần đánh giá chuyển tiếp mỗi quyết định, tính cả nhánh phụ. Đo thêm thời gian thực và bộ nhớ.

## Cách bác bỏ giả thuyết

1. Kiểm tra ảnh train, độ phủ hành động ngược và số kết quả khác nhau từ cùng ảnh. Chỉ dùng nhãn vị trí để đánh giá. Báo riêng trạng thái chưa từng thấy trong train.
2. Huấn luyện bản phân nhánh phẳng và bản mixed có cùng ngân sách tham số xấp xỉ 1,3M, cùng 900 episode, D32, batch 256, 30 epoch và ba seed. Đối chiếu thêm toàn âm, toàn dương và bỏ vận chuyển song song. Giữ kiến trúc, loss đồ thị và số điểm neo tương ứng. Đo cả dấu và cỡ độ cong sau khi train.
3. Cho mỗi predictor mới chạy cả CEM rời rạc có bộ nhớ và planner phân cấp. Đo lại CEM rời rạc có bộ nhớ cho ProductPredictor hiện tại. Mốc [57,3%](results_grid9_l3_discrete/README.md) chỉ thuộc về E. Dùng cùng 50 bài, 25 bước và kiểm tra thêm bộ bài giữ riêng trước khi kết luận.
4. Đo độ chính xác dự đoán kiểu thay đổi ở các bước đẩy, độ trôi của C khi chỉ đi, lỗi tại lần đẩy đầu, tỷ lệ chọn đúng trong tập 140 lượt cố định và thành công vòng kín. Bootstrap theo bài, giữ ba seed cùng cụm. Nếu bản phẳng đạt kết quả tương đương, chưa có bằng chứng cho lợi ích riêng của mixed curvature. Nếu chỉ số chọn đúng tăng nhưng thành công vòng kín đứng yên, kiểm tra khả năng sinh phương án, nhánh bị cắt và lỗi lặp.
