# Cách chạy thử nghiệm predictor trên Grid9 L3 Push

## Những thành phần được giữ cố định

- Dùng đúng lớp encoder của E, 4 lớp tích chập, MLP với chiều ẩn 128, latent 32 và 8 block, mỗi block 4 chiều. Mô hình mới train từ đầu cho từng seed. Checkpoint E được dùng để đọc cấu hình, kiểm tra kích thước và phiên bản dữ liệu. Không nạp trọng số train sẵn của E vào model mới.
- Cả hai bản Mixed có 1.302.792 tham số, trong đó predictor có 83.488. NanoJEPA đối chứng là bản hiện có, D64 và 4.007.488 tham số. Kết quả so với NanoJEPA chịu ảnh hưởng của cả quy mô mạng, regularizer và cách huấn luyện.
- Cùng tập train 900 episode và tập validation 100 episode. Mỗi epoch xáo trộn 53.100 hàng train theo seed, bỏ batch thiếu và dùng 207 batch × 256. Mỗi seed có 6.210 cập nhật trong 30 epoch. Giữ BF16, AdamW, learning rate đỉnh 0,001, warmup một epoch, lịch cosine, LogDet trọng số 0,025 với ridge 0,001 và Spread trọng số 1. Phần LogDet dùng cholesky_ex trong CUDA Graph để tránh đồng bộ CPU và kiểm tra trạng thái phân rã ngay trên GPU.

## Hai thay đổi được thử cùng nhau

**Predictor.** [ProductPredictor](../toy/product_predictor.py) tính log map về gốc từng block. Token đầu vào gồm 4 tọa độ tiếp tuyến, 4 tọa độ gốc của điểm trên manifold, 2 thành phần hành động chuẩn hóa, độ cong chia cho cận 0,1 và hệ số tỉ lệ metric cục bộ. Các token được chiếu sang 64 chiều, cộng embedding định danh block, rồi giao tiếp qua self-attention 4 head. Attention chạy trong không gian đặc trưng chung sau phép chiếu học được. Tám MLP độc lập nhận token và 4 tọa độ tiếp tuyến của block mình, dùng 112 đơn vị ẩn SiLU và xuất 4 thành phần vận tốc cùng 1 logit. Cổng nhân vận tốc với 2 × sigmoid(logit). Dùng exponential map của E để cập nhật tại điểm hiện tại. Trường pred_hidden=256 trong cấu hình lưu kích thước tham chiếu của lớp cha NanoJEPA. Trọng số của MLP tham chiếu đã được thay thế toàn bộ.

**Loss nhiều bước.** [Trainer](../toy/grid9_product.py) dự đoán tự hồi quy từ một ảnh đầu, không đưa ảnh thật trung gian vào predictor. Ở các bước 1, 2, 4 và 8, lấy trung bình bình phương khoảng cách geodesic chia 32 trên những mẫu hợp lệ. Tổng có trọng số tương ứng 8/15, 4/15, 2/15 và 1/15. Có 53.100, 52.200, 50.400 và 46.800 điểm đầu hợp lệ. Các đoạn ngắn được đệm bằng ảnh cuối và action hợp lệ cuối của cùng episode. Phần đệm bị loại khỏi loss dự đoán. Encoder dùng BatchNorm chung khi xử lý ảnh đầu cùng bốn ảnh đích. LogDet và Spread chỉ dùng hai biên của chuyển tiếp một bước như E. Thử nghiệm đồng thời đổi mạng và loss. Để tách đóng góp của từng thay đổi cần bổ sung E với loss nhiều bước và predictor mới với loss một bước.

## Cách chấm

1. **Planning vòng kín.** CleanJepa CEM gốc với 50 bài L3, task seed 0, walk 12, min_dist 2, horizon 8, 200 mẫu, top 20, 5 vòng. Thực thi một bước rồi lập kế hoạch lại, tối đa 25 bước. Thành công nếu khối tới ô đích ở bất kỳ bước nào. Hai bản Mixed dùng tổng bình phương khoảng cách geodesic ở cuối rollout. NanoJEPA dùng Euclidean bình phương. Tái sử dụng các kết quả planning gốc của [E](../results_grid9_e32/) và [NanoJEPA](../results_grid9_e32/references.json), kiểm tra cùng cấu hình, phiên bản dữ liệu, khoảng cách mục tiêu và kết quả policy ngẫu nhiên.
2. **Sai số rollout.** Tính trên 5.200 đoạn có đủ 8 bước trong 100 episode validation. Với mỗi checkpoint, lấy căn của tổng bình phương khoảng cách từ dự đoán tới latent thật chia cho tổng bình phương khoảng cách từ latent ban đầu tới latent thật. Lấy trung bình ba tỷ lệ sau khi tính riêng từng seed. Mốc 100% tương ứng với giữ nguyên latent đầu. Tập có đẩy gồm những tiền tố trong đó khối đã đổi ô ít nhất một lần. Bước 1 có 345 tiền tố loại này, bước 8 có 1.708. Mẫu số thay đổi giữa các nhóm và model.
3. **Xếp hạng.** Chấm lại [cùng 400 chuỗi cho mỗi bài và seed](../results_grid9_l3_ranking/README.md), gồm 200 từ CEM của NanoJEPA và 200 từ CEM của E ở vòng 5 trước lọc. Model mới không đóng góp phương án vào tập này. Chuẩn vật lý là số ô Manhattan từ khối tới đích sau 8 bước. Chấm lần lượt bằng action liên tục của planner, bằng bước rời rạc thực thi hoặc bằng ảnh thật cuối đoạn qua encoder. Phép đo ảnh thật dùng simulator chỉ để chẩn đoán. Recall@20 được tính theo kỳ vọng khi phá hòa, regret tính theo số ô so với phương án tốt nhất trong tập.
4. **Representation.** Với từng model, fit hồi quy tuyến tính từ latent chuẩn hóa sang hàng và cột khối trên 51.196 ảnh train đã loại trạng thái trùng ảnh đầu hoặc ảnh đích của 50 bài. Báo lỗi Manhattan trên 5.900 ảnh validation. Phép đo láng giềng dùng 1.703 trạng thái khác nhau trong 6.000 ảnh validation, tìm 10 láng giềng gần nhất loại chính nó rồi tính tỷ lệ cùng ô khối. Không dùng nhãn khối trong huấn luyện world model hoặc CEM.
5. **Đối chứng lúc suy luận.** Giữ encoder và metric chấm điểm, thay Exp Map bằng phép cộng trong cả 8 bước. Với predictor mới, thử thêm đặt độ cong bằng 0 trong cả đặc trưng đầu vào và phép cập nhật. Các phép can thiệp trên checkpoint đã học có thể làm thay đổi phân phối đầu vào. Chúng chỉ đo độ nhạy khi suy luận, chưa tách được giá trị của độ cong trong huấn luyện.
6. **Độ bất định.** Bootstrap ghép cặp 10.000 lần theo 50 bài với planning và ranking, theo 100 episode với rollout. Giữ ba seed của mỗi cụm cùng nhau. Các khoảng này chưa bao quát đầy đủ biến thiên giữa seed train.

## Tái lập

Trên GX10, thư mục thử nghiệm là ~/projects/mixedwm/nano/mixpredL3.vC5ohhWv. Mã được lưu trong source/toy. Để chạy lại trong thư mục đầu ra mới, dùng các lệnh sau từ nano với các checkpoint và tập phương án cũ vẫn có sẵn.

~~~bash
source env.sh
src="$PWD/mixpredL3.vC5ohhWv/source"
export HF_HUB_OFFLINE=1 PYTHONPATH="$src:$PYTHONPATH"
d=$(mktemp -d "$PWD/mixpredL3.XXXXXXXX")
for s in 1 2 3; do
    "$PY" -B -u -m toy.grid9_product --seed "$s" --root "$d/runs" || exit 1
done
"$PY" -B -u -m toy.eval_product_l3 --root "$d/runs" --out "$d/eval"
~~~

Để dùng checkpoint với CleanJepa, nạp lớp GridProduct trong môi trường có NanoJEPA và CleanJepa trên PYTHONPATH.

~~~python
import torch
from toy.grid9_product import GridProduct, GridEView

ck = torch.load("l3_s1/epoch30.pt", map_location="cpu", weights_only=False)
model = GridProduct()
model.load_state_dict(ck["model"], strict=True)
view = GridEView(model.eval().cuda().to(memory_format=torch.channels_last), ck["amp"]).eval()
~~~

Trong workspace, chạy [compare.py](compare.py) rồi [plot.py](plot.py) để tái tạo bảng và hình từ các kết quả đã tải về. Phần tổng hợp dùng NumPy, SciPy, scikit-learn và Matplotlib. Các bước kiểm tra gồm đối chiếu SHA-256 checkpoint, kiểm tra số epoch, đối chiếu chuẩn simulator với tập ứng viên cũ và so sánh kết quả chạy lại của hai baseline với các mảng lưu trước đó.
