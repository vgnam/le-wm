# Grid9 L3 Push · Mixed E D32 và NanoJEPA D64

[Mở bộ hình tương tác ngoại tuyến](L3.html) · [PDF seed 1](L3_seed1.pdf) · [PDF seed 2](L3_seed2.pdf) · [PDF seed 3](L3_seed3.pdf) · [27 hình PNG 300 dpi](figures/) · [Số đo từng seed](metrics.json)

**Trên ảnh thật, cả hai encoder đều tạo các nhóm có vị trí khối gần nhau. NanoJEPA phân nhóm theo ô khối rõ hơn và dự đoán tương lai với sai số tương đối thấp hơn.** Khoảng cách vị trí agent giữa các láng giềng nhỏ hơn một chút ở E. Kết quả này bổ sung góc nhìn về cấu trúc cục bộ cho [phép đo xếp hạng trên các phương án CEM](../results_grid9_l3_ranking/README.md).

Trong bản HTML, chọn một ô trong bảng màu để lọc các trạng thái hoặc chọn một chấm để tìm cùng mẫu ở những biểu đồ còn lại. Trong mục Rollout, chọn một cặp để theo dõi cả đoạn qua bốn thời điểm. Có thể đổi seed ở góc phải.

## 1. So sánh hai model theo vị trí agent

![Màu biểu thị vị trí agent trên cùng 1.000 trạng thái của seed 1](preview-1.png)

## 2. Vị trí khối

![Cùng tọa độ với hình trên, màu biểu thị vị trí khối](preview-2.png)

Hai hình dùng chung tọa độ, chỉ đổi màu. Trên 1.703 trạng thái khác nhau của tập validation, tìm 10 láng giềng gần nhất của mỗi trạng thái trong latent gốc, loại chính nó. Các giá trị dưới đây là trung bình ba checkpoint theo seed. Khoảng cách vật lý dùng số ô Manhattan, không tính tường hay chi phí đi vòng.

| Chỉ số | NanoJEPA D64 | Mixed E D32 |
|---|---:|---:|
| Láng giềng có cùng ô khối ↑ | 88,45% | 75,14% |
| Khoảng cách giữa hai vị trí khối ↓ | 0,119 ô | 0,268 ô |
| Khoảng cách giữa hai vị trí agent ↓ | 2,056 ô | 1,945 ô |
| Tỷ lệ phương sai do hai trục PCA giữ lại trên mẫu vẽ | 8,35% | 13,54% |

Chọn ngẫu nhiên hai trạng thái khác nhau cho khoảng cách trung bình 5,46 ô đối với khối và 5,26 ô đối với agent. Tỷ lệ cùng ô khối của NanoJEPA nằm trong khoảng 88,31–88,53% qua ba seed, của E trong khoảng 74,56–75,44%. Độ thuần nhất của láng giềng phản ánh cách tổ chức cục bộ. Linear probe đo khả năng giải mã bằng một ánh xạ tuyến tính trên toàn bộ latent, nên hai thứ hạng có thể khác nhau.

## 3. Từng block của Mixed E

[PCA](figures/s1_blocks_pca.png) · [t-SNE](figures/s1_blocks_tsne.png) · [UMAP](figures/s1_blocks_umap.png)

![Tám block trên cùng một mẫu, t-SNE seed 1](preview-4.png)

Mỗi block gồm 4 chiều. Trong từng block riêng, khoảng cách vị trí khối giữa các láng giềng trung bình qua ba seed từ 1,38 đến 1,84 ô. Khi dùng toàn bộ 32 chiều, con số này là 0,27 ô. Việc ghép block giúp phân biệt vị trí khối tốt hơn từng block riêng lẻ trong phép đo này. Chưa thể quy hiệu quả cho dấu của độ cong hay kết luận từng block đã chuyên môn hóa. Các seed được khởi tạo theo cùng thứ tự dấu nhưng không có ràng buộc khớp ngữ nghĩa từng block.

## 4. Latent thật và dự đoán nhiều bước

[PCA](figures/s1_roll_pca.png) · [t-SNE](figures/s1_roll_tsne.png) · [UMAP](figures/s1_roll_umap.png)

![Cặp thật và dự đoán, PCA seed 1](preview-6.png)

Dùng hành động thực trong dữ liệu. Sau ảnh khởi đầu, predictor nhận latent do chính nó dự đoán ở bước trước. Với mỗi model và seed, gộp các điểm thật lẫn dự đoán của cả bốn horizon, loại điểm trùng rồi fit một phép chiếu duy nhất cho mỗi phương pháp. Hình có 160 đoạn lấy mẫu đồng đều, bao gồm 60 đoạn có dịch chuyển khối trước hoặc tại bước 8.

**Tỷ lệ RMSE so với giữ nguyên latent đầu**, tính riêng từng checkpoint trong không gian gốc rồi lấy trung bình ba seed. Với khoảng cách d của model, tỷ lệ bằng căn bậc hai của tổng bình phương khoảng cách dự đoán đến latent thật chia cho tổng bình phương khoảng cách latent đầu đến latent thật. Mức 100% tương ứng với dự đoán giữ nguyên trạng thái. Giá trị thấp hơn tốt hơn.

| Tập đoạn | 1 bước | 2 bước | 4 bước | 8 bước |
|---|---:|---:|---:|---:|
| NanoJEPA · toàn bộ | 21,6% | 22,2% | 24,5% | 32,2% |
| Mixed E · toàn bộ | 31,1% | 33,5% | 38,8% | 50,0% |
| NanoJEPA · có đẩy | 13,6% | 16,2% | 21,0% | 30,3% |
| Mixed E · có đẩy | 39,2% | 39,3% | 43,8% | 52,5% |
| NanoJEPA · chưa đẩy | 24,2% | 25,8% | 28,0% | 35,7% |
| Mixed E · chưa đẩy | 29,1% | 31,0% | 34,9% | 46,5% |
| Số đoạn đã đẩy trong 5.200 đoạn | 345 | 596 | 1.036 | 1.708 |

Một đoạn được coi là có đẩy khi khối đã đổi ô ít nhất một lần trong tiền tố đang xét, kể cả khi sau đó trở lại ô cũ. Thành phần nhóm và mẫu số thay đổi theo horizon. Ở bước đầu có đẩy, E đã có sai số tương đối cao hơn NanoJEPA ở cả ba seed. Nên kiểm tra chuyển trạng thái khi tiếp xúc bên cạnh sai số tích lũy. Tỷ lệ này đo sai số latent trong hệ quy chiếu riêng của từng model, không phải phần trăm dự đoán sai ô, tỷ lệ thành công planning hay phép đo trực tiếp lượng thông tin mất đi.

## Đối chứng đổi metric

![So sánh tọa độ Euclidean và geodesic trên cùng E](preview-9.png)

Trên E, 99,79% thành viên trong danh sách 10 láng giềng được giữ lại khi chuyển từ Euclidean sang geodesic. Vị trí các cụm trên mặt phẳng vẫn có thể thay đổi. Khoảng trống, hướng xoay, kích thước cụm và độ dài đường nối trên hình không thích hợp để so sánh định lượng giữa các phép chiếu. Kết quả trên checkpoint đóng băng chưa tách được đóng góp của hình học trong quá trình train. E có 1,30M tham số, NanoJEPA có 4,01M.

## Dữ liệu và cách tái lập

- [Nguồn, mã SHA-256 của sáu checkpoint và độ cong](data/meta.json). GX10 chạy encoder, predictor và cả ba phép chiếu. Các biểu đồ và bảng được tổng hợp cục bộ. Không huấn luyện lại.
- Tập validation gồm 100 episode, 6.000 ảnh đã đối chiếu từng pixel với Grid9. Các episode tách khỏi train, nhưng cùng một cấu hình agent và khối có thể xuất hiện ở nhiều episode. Dùng 1.000 trạng thái lấy mẫu không hoàn lại trong 1.703 trạng thái khác nhau để vẽ. Dùng đủ 5.200 cửa sổ 8 bước có thể chồng lấn để đo rollout. Đã đối chiếu từng bước với simulator. Mẫu ở mọi phương pháp và checkpoint dùng chung [chỉ số và nhãn](data/samples.npz).
- PCA dựa trên tọa độ gốc có trừ trung bình. t-SNE và UMAP nhận độ dài geodesic cho E và Euclidean cho NanoJEPA. t-SNE khởi tạo từ PCA, perplexity 30, 1.000 vòng. UMAP dùng 15 láng giềng, min_dist 0,1, khởi tạo spectral. Seed lấy mẫu và phép chiếu là 42. [Ví dụ thông số phần mềm](data/fit1.json).
- Script trên GX10 đặt tại ~/projects/mixedwm/nano/latentL3.2budQcUw. Môi trường UMAP được cài riêng vào deps. Để tái lập trong thư mục mới, chép extract.py và project.py vào đó rồi chạy từ thư mục nano với d trỏ tới thư mục mới.

~~~bash
source env.sh
export HF_HUB_OFFLINE=1 PYTHONPATH="$d/deps:$PWD/grid9E32.YsqaIwTS/source:$PYTHONPATH"
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
~/.local/bin/uv pip install --python "$PY" --target "$d/deps" --no-deps numba==0.61.2 llvmlite==0.44.0 pynndescent==0.5.13 umap-learn==0.5.9.post2
"$PY" -B "$d/extract.py"
"$PY" -B "$d/project.py"
~~~

Để vẽ lại cục bộ từ các mảng đã lưu, chạy lần lượt metrics.py, plot.py và atlas.py trong thư mục báo cáo với NumPy, SciPy, scikit-learn và Matplotlib. Các ảnh xem trước trong README được tạo bằng pdftoppm từ PDF seed 1.
