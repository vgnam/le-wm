# Mixed curvature trong representation learning và ứng dụng cho Mixed JEPA

**Câu hỏi cho bản E trên Grid9 L3 Push** là liệu có block nào dự đoán được tác động của hành động lên khối qua nhiều bước, và liệu ta có đọc được tín hiệu đó khi xếp hạng các chuỗi hành động. Dấu của độ cong tự nó chưa trả lời được hai câu này.

## Tám công trình và cách họ dùng hình học

### 1. Chọn không gian theo cấu trúc dữ liệu

**[Gu và cộng sự, Learning Mixed-Curvature Representations in Products of Model Spaces, ICLR 2019](https://openreview.net/pdf?id=HJxeWnCcF7)**. Tác giả gọi cách chọn số thành phần, loại hình học và số chiều của từng thành phần là *signature*. Họ ước lượng độ cong cục bộ của đồ thị để gợi ý signature rồi học embedding sao cho khoảng cách trong không gian tích tái hiện khoảng cách trên đồ thị. Cấu trúc phân nhánh gợi ý hyperbolic, chu trình gợi ý spherical. Đây là thiên hướng mô hình hóa, chưa đủ để gán sẵn một block cho vị trí hay tiếp xúc.

**[Skopek và cộng sự, Mixed-curvature Variational Autoencoders, ICLR 2020, §3](https://arxiv.org/pdf/1911.08411#page=7)**. Hình học đi vào cả phân phối prior và posterior. Ở biến thể universal, tác giả khởi động với các thành phần phẳng, sau đó gán độ cong nhỏ âm, dương hoặc bằng 0 theo nhóm. Họ giữ độ cong cố định cho encoder và decoder ổn định rồi cho các thành phần cong học tiếp và đổi dấu. Với E có thể so sánh lịch này với việc học độ cong ngay từ đầu. Giữ số chiều và số lần cập nhật bằng nhau.

### 2. Học thành phần nào nên đóng góp

**[Zhang và cộng sự, Switch Spaces, §4](https://arxiv.org/pdf/2102.08688#page=4)**. Một mạng chọn top-k không gian cho từng mẫu và kết hợp điểm số của chúng theo trọng số. Loss cân bằng tải hạn chế việc luôn chọn cùng vài thành phần. Một mẫu có thể dùng tập không gian khác mẫu kế tiếp.

**[Nguyen-Van và cộng sự, Improving Heterogeneous Graph Learning with Weighted Mixed-Curvature Product Manifold](https://arxiv.org/pdf/2307.04514#page=6)**. Tác giả dùng attention trên thông tin cấu trúc đồ thị để học trọng số cho từng thành phần trong tổng khoảng cách bình phương. Trọng số mô tả đồ thị đầu vào. Trong Switch Spaces, quyết định chọn thành phần diễn ra ở cấp từng mẫu.

**Gợi ý cho E.** Thử lần lượt tổng hiện tại, tổng sau chuẩn hóa thang đo, trọng số toàn cục và trọng số phụ thuộc ảnh đầu cùng ảnh đích. Với một bài toán, giữ cùng trọng số cho mọi chuỗi hành động để việc so sánh có chung tiêu chí. Có thể dùng

$$
J(a_{1:h})=\sum_i w_i(z_0,z_g)\,
\frac{d_{\kappa_i}^2(\hat z_{h,i},z_{g,i})}{s_{i,h}+\epsilon},
\qquad w_i\geq 0,\quad \sum_i w_i=1.
$$

Ước lượng thang đo $s_{i,h}$ bằng khoảng cách bình phương trung bình trên tập train. Nếu dùng khoảng cách thật của khối để học trọng số thì đây là một đối chứng có giám sát. Tách riêng kết quả đó khỏi JEPA tự giám sát.

### 3. Đưa hình học vào dự đoán và trao đổi thông tin

**[Han và cộng sự, DyERNIE, EMNLP 2020, §3](https://aclanthology.org/2020.emnlp-main.593.pdf#page=4)**. Trên đồ thị tri thức theo thời gian, mỗi thực thể có vị trí ban đầu và vận tốc ở từng thành phần. Tác giả cộng dịch chuyển theo thời gian trong không gian tiếp tuyến tại gốc rồi dùng exponential map để trở lại manifold. Có thể tính trực tiếp vị trí tại thời điểm cần hỏi. Đây là mô hình theo thời gian của thực thể, chưa xử lý tác động của chuỗi hành động vật lý.

**[Cho và cộng sự, Curve Your Attention, NeurIPS 2023, §4.2](https://arxiv.org/pdf/2309.04082#page=5)**. Mỗi attention head hoạt động trong một thành phần có độ cong học được. Value là điểm trên manifold. Query và key là vector tiếp tuyến được chuyển về cùng điểm gốc trong head trước khi lấy tích vô hướng. Nếu áp dụng cho E, có thể cho từng head xử lý một block cùng hành động rồi học phép chiếu sang không gian chung để trộn thông tin giữa các head.

**Gợi ý cho E.** So sánh hai cách đi đến cùng thời điểm $h$. Một nhánh lặp predictor một bước $h$ lần như hiện tại. Nhánh kia nhận $z_0$ cùng toàn bộ tiền tố hành động và dự đoán trực tiếp dịch chuyển từng block đến bước $h$. Đo cả hai so với encoder của ảnh thật. Nếu chỉ ép hai nhánh khớp nhau, cả hai vẫn có thể cùng sai.

### 4. Học bằng cách phân biệt các kết quả

**[Sun và cộng sự, A Self-Supervised Mixed-Curvature Graph Neural Network, AAAI 2022](https://arxiv.org/pdf/2112.05393)**. Mô hình dùng attention trong và giữa các thành phần. Các phép chiếu Riemannian tạo ra nhiều góc nhìn để học tương phản cả trong cùng một góc nhìn và giữa các góc nhìn. Cách này tạo tín hiệu học riêng cho từng thành phần bên cạnh biểu diễn tổng hợp.

**[ProCLIP, Product Space Multimodal Contrastive Alignment, bản workshop](https://openreview.net/pdf?id=Sp3BrGpo5w)**. Tác giả đóng băng đặc trưng CLIP, học các projection head sang ba thành phần hyperbolic, Euclidean và spherical, rồi dùng khoảng cách tích có trọng số trong loss tương phản hai chiều. Ở cấu hình 3 × 64 chiều trên Flickr30k, [Bảng 1](https://openreview.net/pdf/c13b68e004a77b89f02ed866a3aa3eedb0de736d.pdf#page=4) báo cáo Recall@1 ảnh sang văn bản đạt 80,8% so với 77,4% của spherical. Recall@10 tương ứng là 97,8% và 98,1%. Lợi ích phụ thuộc vào ngưỡng đánh giá.

**Gợi ý cho E.** Với cùng ảnh đầu, lấy nhiều chuỗi hành động có ảnh cuối thực tương ứng. Dùng latent dự đoán để tìm đúng ảnh cuối trong nhóm ở các horizon 1, 2, 4, 8. Muốn giải bài này, predictor phải phân biệt tác động của hành động vì mọi phương án đều có cùng ảnh đầu. Cần có dữ liệu phân nhánh từ cùng trạng thái. Với Grid9 có thể tạo riêng trên tập train bằng simulator và báo cáo rõ ngân sách dữ liệu bổ sung. Gộp các ảnh cuối giống hệt nhau thành nhiều đáp án đúng. Nếu muốn coi cùng vị trí khối là cùng đáp án bất kể vị trí agent, cần báo cáo riêng việc dùng nhãn simulator. Tìm đúng ảnh cuối và xếp hạng theo khoảng cách tới đích là hai nhiệm vụ khác nhau, cần đo cả hai.

## E hiện đang dùng độ cong ở đâu?

[Predictor của E](toy/pusht_curvature.py#L38) dùng MLP chung sinh vector vận tốc rồi [cập nhật từng block bằng exponential map](toy/curvature.py#L93). [Khoảng cách](toy/curvature.py#L96) cộng bình phương khoảng cách của các block với hệ số 1. Độ lớn đóng góp thực tế vẫn phụ thuộc vào thang đo từng block. [Spread](toy/static_spread.py#L70) lấy trị tuyệt đối sau khi cộng độ lệch có dấu giữa các block. Các độ lệch trái dấu có thể triệt tiêu nhau. Giá trị nhỏ cũng có thể xuất hiện khi mọi block gần phẳng.

Trên [L3 Push](results_grid9_l3_ranking/README.md), giữ nguyên E D32 và thay cách tính cost trên cùng rollout, top 20 Euclidean và geodesic có **2.979/3.000 lượt chọn chung (99,3%)**. Trung vị của độ thay đổi tương đối tuyệt đối của cost là 0,139%, phân vị 95 là 0,529%. Đây là độ đồng thuận giữa hai cách chấm, độc lập với việc chấm đúng hay sai so với simulator. Kết quả chỉ kiểm tra tác dụng trực tiếp của việc đổi cost trên checkpoint đã train.

| Đầu vào của phép đo trên E | Spearman của geodesic so với khoảng cách khối thật | Spearman của linear probe so với khoảng cách khối thật |
|---|---:|---:|
| Ảnh cuối thật qua encoder | 0,588 | 0,777 |
| Rollout 8 bước dùng hành động rời rạc được thực thi | 0,153 | 0,134 |
| Rollout 8 bước dùng hành động liên tục của CEM | 0,016 | 0,030 |

Probe được fit trên ảnh thật. Khi áp dụng lên rollout, mức giảm có thể đến từ thay đổi phân phối latent, sai số động lực học hoặc cả hai. Việc cho predictor nhận đúng bước đi mà môi trường thực thi đã cải thiện kết quả đáng kể trên tập ứng viên cố định. Cần giữ đối chứng này khi đánh giá phương pháp mới.

## Thứ tự thí nghiệm đề xuất

1. **Đóng băng E.** Chạy lại các tiền tố dài 1, 2, 4, 8 bằng bước đi thực thi. Đo thứ hạng từng block trên ảnh thật và rollout, cùng thay đổi khi bỏ từng block khỏi tổng. Phân nhóm có và không có tiếp xúc với khối. So sánh probe fit trên ảnh thật với probe fit riêng trên rollout train cho từng horizon, đánh giá trên bài giữ lại. Nếu probe thứ hai phục hồi mạnh, tín hiệu vẫn đọc được tuyến tính trong hệ tọa độ của rollout. Nếu cả hai đều yếu, vẫn cần kiểm tra khả năng đọc phi tuyến.
2. **Nếu vài block còn xếp hạng tốt**, thử trọng số theo Switch Spaces. Học trọng số chỉ trên train, chọn cấu hình trên validation và đánh giá thêm trên các bài mới vì 50 bài cũ đã được phân tích nhiều lần.
3. **Nếu các block đều suy giảm theo horizon**, ưu tiên loss dự đoán nhiều bước, sau đó thêm loss phân biệt tương lai cùng ảnh đầu và so với nhánh dự đoán trực tiếp. Tách từng thay đổi để ước lượng đóng góp.
4. **Đối chứng hình học.** Với cải tiến được chọn, chạy cả bản phẳng và bản mixed, mỗi bản có và không có cải tiến, cùng D32, backbone, dữ liệu, số cập nhật và seed. So sánh mức tăng giữa hai bản. Nếu cả hai tăng tương đương, có bằng chứng cho cải tiến chung. Để kiểm tra lợi ích riêng của việc phối hợp nhiều dấu độ cong, bổ sung bản chỉ dương và chỉ âm. Đánh giá cuối bằng MPC vòng kín bên cạnh Spearman, Recall@20 và regret.

## Tái lập phép đo độ trùng top 20

Chạy Python từ thư mục gốc repo với NumPy. Mỗi seed train dùng lại cùng 50 bài. Mỗi bài có 200 ứng viên từ mỗi planner ở vòng CEM thứ năm, trước lọc elite. Mỗi chỉ số ứng viên được tính riêng dù một số chuỗi có thể đưa đến cùng trạng thái.

~~~python
from pathlib import Path
import numpy as np

root = Path("results_grid9_l3_ranking/raw")

def pool(seed):
    runs = [np.load(root / f"l3_s{seed}_{src}.npz")["planner"] for src in ("nano", "E")]
    return np.concatenate(runs, axis=-1)

data = np.stack([pool(s) for s in (1, 2, 3)])
a, b = data[:, 1].reshape(-1, 400), data[:, 2].reshape(-1, 400)

def elite(x):
    order = np.argsort(x, axis=1)
    sx = np.take_along_axis(x, order, axis=1)
    assert np.all(sx[:, 19] < sx[:, 20])
    return order[:, :20]

overlap = [len(set(i) & set(j)) for i, j in zip(elite(a), elite(b))]
print(sum(overlap), np.mean(overlap) / 20, np.percentile(abs(b-a) / a * 100, [50, 95]))
~~~
