# Push-T · So sánh dự đoán vật lý của hai checkpoint trên GX10

**NanoJEPA cho sai số thấp hơn với probe MLP ở mọi horizon expert và dự đoán đúng hướng tác động lên khối T hơn trên các cặp hành động CEM.** Ngay cả khi được cung cấp ảnh thật ở bước đích, probe của Mixed Running D64 vẫn giải mã vị trí và góc kém hơn. Các phép đo chưa tách hoàn toàn ảnh hưởng của encoder, predictor và probe.

## 1. Sai số dự đoán vật lý

Chọn ngẫu nhiên một đoạn trong mỗi episode validation đủ 100 bước môi trường, tổng cộng 1.389 episode. Dùng cùng điểm đầu cho mọi horizon, cùng hành động expert và ảnh đích gốc trong dataset. Mỗi bước mô hình tương ứng 5 bước môi trường. Báo cáo trung bình khoảng cách Euclid cho từng vị trí trong hệ tọa độ 512 × 512 của Push-T và trung bình sai lệch góc tuyệt đối theo cung ngắn nhất. Mỗi ô ghi **NanoJEPA / Mixed Running D64**.

| Bước mô hình | Bước môi trường | Tác nhân (px) ↓ | Khối T (px) ↓ | Góc khối T (°) ↓ |
|---:|---:|---:|---:|---:|
| 1 | 5 | 3,61 / 7,46 | 2,74 / 6,23 | 1,64 / 5,10 |
| 2 | 10 | 4,46 / 9,75 | 3,45 / 8,47 | 2,17 / 6,94 |
| 5 | 25 | 6,54 / 14,03 | 6,85 / 16,10 | 4,53 / 13,03 |
| 10 | 50 | 9,12 / 18,44 | 14,42 / 31,18 | 9,95 / 25,60 |
| 20 | 100 | 13,60 / 24,09 | 26,12 / 44,47 | 17,08 / 29,09 |

Ở 25 bước môi trường, chênh lệch Mixed trừ Nano về vị trí khối T là +9,25 px (khoảng tin cậy bootstrap 95% từ +8,63 đến +9,87). Chênh lệch góc là +8,50° (từ +7,53 đến +9,49).

| Đối chứng ở 25 bước môi trường | Tác nhân (px) | Khối T (px) | Góc (°) |
|---|---:|---:|---:|
| Giải mã latent từ ảnh đích thật so với trạng thái thật | 3,39 / 7,30 | 3,10 / 8,61 | 2,03 / 7,44 |
| Giải mã latent dự đoán so với giải mã latent từ ảnh đích thật | 6,36 / 13,95 | 6,27 / 14,37 | 4,15 / 10,98 |

Hai đối chứng đều cho thấy chênh lệch. Không thể lấy hiệu hai khoảng cách để tính riêng lỗi dynamics. Với probe tuyến tính, sai số vị trí khối T ở H5 là 33,14 / 37,61 px, lớn hơn nhiều so với MLP. Ở H1 và H2, probe tuyến tính cho Mixed lợi thế về vị trí khối T. Kết quả phụ thuộc khả năng đọc latent.

## 2. Tác động của hai chuỗi hành động khác nhau

Chọn 256 episode validation khác nhau, mỗi episode một điểm đầu đủ 25 bước. Tập này có thể giao với tập expert ở mục 1. Dùng cùng ảnh render sau khi đặt trạng thái cho cả hai mô hình và tất cả nhánh. Mỗi chuỗi chạy đủ 25 bước trong simulator, kể cả sau khi chạm goal. Chuỗi expert phát lại ở đây khác rollout trên dữ liệu ghi sẵn vì simulator được khởi tạo lại từ trạng thái quan sát được.

Mỗi điểm đầu có 89 chuỗi, gồm một expert, 16 mẫu Gaussian ở vòng CEM 1, 8 mẫu mỗi mô hình ở mỗi vòng 10 và 30, cùng 40 chuỗi thêm nhiễu. Tổng cộng 22.784 lượt. Các mẫu CEM được lấy trước khi chọn elite, với 300 mẫu, top 30 và 30 vòng. Đã xác nhận hai mô hình sinh cùng mẫu vòng 1. Cả hai cùng dự đoán tất cả các chuỗi.

Đặt φ(s) = (x tác nhân, y tác nhân, x khối, y khối)/20 nối với (cos θ, sin θ)/(π/9). Với mỗi cặp i, j từ một điểm đầu, so sánh Δ = φ(sᵢ) − φ(sⱼ) với Δ dự đoán. MSE là trung bình bình phương chuẩn Euclid của sai lệch hai vector. Cosine khối T dùng riêng hai tọa độ khối và hai thành phần góc. Loại vector thật có chuẩn ≤ 10⁻⁹ khỏi cosine, giữ trong MSE. Dự đoán vector bằng 0 khi vector thật khác 0 nhận cosine 0.

| Tập phương án | Số cặp | MSE ↓ | Sai số chênh lệch vị trí khối T (px) ↓ | Cosine toàn trạng thái ↑ | Cosine khối T ↑ |
|---|---:|---:|---:|---:|---:|
| Ngẫu nhiên | 30.720 | 2,585 / 5,706 | 13,09 / 21,40 | 0,897 / 0,828 | 0,568 / 0,309 |
| CEM vòng 10 | 14.336 | 4,855 / 7,683 | 22,47 / 29,95 | 0,842 / 0,750 | 0,576 / 0,313 |
| CEM vòng 30 | 14.336 | 1,787 / 2,465 | 12,19 / 15,18 | 0,805 / 0,713 | 0,541 / 0,291 |

Mỗi vòng CEM 10 hoặc 30 sử dụng mọi cặp trong từng nhóm 8 phương án, rồi gộp hai nguồn với trọng số bằng nhau. Tại vòng 30, chênh lệch MSE là +0,677 (khoảng 95% từ +0,548 đến +0,833). Chênh lệch cosine khối T trên 12.682 cặp có thay đổi thật là −0,249 (từ −0,277 đến −0,220). Khi phương án hội tụ, chênh lệch vật lý giữa các chuỗi cũng thay đổi. MSE thấp hơn giữa hai vòng không tự chứng minh xếp hạng tốt hơn.

Kiểm tra độ bền của kết quả vòng 30:

- Chỉ xét các cặp có điểm đầu và hai điểm cuối trong khung 0–512, MSE là 1,807 / 2,512. Toàn bộ benchmark có 1 điểm đầu và 390 điểm cuối vượt khung. Không tự ý cắt action để sửa các trường hợp này.
- Trên 202 điểm đầu có tiếp xúc ở ít nhất 5 bước khi phát lại expert, MSE là 2,009 / 2,737. Bộ đếm tiếp xúc của môi trường có thể tính cả tường.
- Với probe tuyến tính, MSE là 2,405 / 2,328, khoảng 95% của chênh lệch chứa 0. Cosine riêng khối T vẫn nghiêng về NanoJEPA, 0,394 / 0,304. Cần giữ giới hạn này khi diễn giải kết quả MLP.

## 3. Độ nhạy theo mức nhiễu

Với mỗi chuỗi expert, cộng nhiễu Gaussian vào từng thành phần của 25 hành động trong đơn vị độ lệch chuẩn action của checkpoint. Dùng lại 8 hướng nhiễu cho cả 5 mức σ và cả hai mô hình. So sánh mỗi chuỗi nhiễu với chuỗi expert cùng điểm đầu, 2.048 cặp mỗi mức. Tỷ lệ biên độ là căn bậc hai của tổng năng lượng dự đoán chia cho tổng năng lượng thật. Tỷ lệ 1 cho biết đúng về biên độ tổng thể, vẫn có thể sai hướng.

| σ | MSE ↓ | Cosine toàn trạng thái ↑ | Cosine khối T ↑ | Tỷ lệ biên độ toàn trạng thái |
|---:|---:|---:|---:|---:|
| 0,01 | 0,0064 / 0,0121 | 0,513 / 0,322 | 0,354 / 0,137 | 0,556 / 1,073 |
| 0,03 | 0,0364 / 0,0471 | 0,754 / 0,556 | 0,555 / 0,232 | 0,456 / 0,620 |
| 0,1 | 0,158 / 0,220 | 0,835 / 0,696 | 0,627 / 0,344 | 0,586 / 0,700 |
| 0,3 | 0,846 / 1,368 | 0,849 / 0,726 | 0,651 / 0,368 | 0,665 / 0,735 |
| 1 | 4,268 / 7,712 | 0,859 / 0,744 | 0,657 / 0,362 | 0,836 / 0,822 |

### Đối chứng số học

Lượt chạy riêng huấn luyện lại hai probe theo cùng quy trình. Trong lượt này, mỗi mô hình dùng chung encoder, latent ban đầu và probe cho cả hai chế độ predictor. Đã kiểm tra từng hành động khớp chính xác với lượt chính. So sánh trong cùng lượt đối chứng vì kết quả BF16 có thể dao động nhẹ giữa các lượt.

| σ | Cosine Nano, BF16 → FP32 | Cosine Mixed, BF16 → FP32 |
|---:|---:|---:|
| 0,01 | 0,525 → 0,834 | 0,324 → 0,726 |
| 0,03 | 0,759 → 0,839 | 0,561 → 0,729 |
| 0,1 | 0,836 → 0,845 | 0,698 → 0,733 |
| 0,3 | 0,849 → 0,851 | 0,726 → 0,730 |
| 1 | 0,859 → 0,859 | 0,745 → 0,745 |

Ở σ = 0,01, mức tăng cosine của Mixed là +0,402 (khoảng 95% +0,378 đến +0,427). Độ chính xác số giải thích một phần đáng kể hiện tượng giảm cosine khi nhiễu rất nhỏ. Khi dùng FP32, cosine riêng khối T ở σ = 0,01 vẫn chênh lệch 0,628 / 0,360. Chưa đo tỷ lệ planning thành công với FP32.

## Tái lập và dữ liệu

- NVIDIA GB10, PyTorch 2.14.1+cu130. Dùng checkpoint seed 1 trên cùng backbone NanoJEPA, không cập nhật trọng số, không PCA hay Mahalanobis. Hai encoder dùng cùng 100.000 ảnh train để fit probe riêng. MLP có hai lớp ẩn 512, GELU, AdamW, 4.000 bước với batch 2.048. Đầu ra gồm hai tọa độ tác nhân, hai tọa độ khối, cos và sin góc. Tập validation theo split gốc tách biệt theo episode.
- Khoảng 95% lấy percentile từ 2.000 lần bootstrap ghép cặp theo episode, giữ mọi phương án cùng điểm đầu trong một nhóm. Khoảng này không phản ánh biến thiên khi huấn luyện checkpoint hoặc probe khác.
- [Metadata](metadata.json) ghi episode và chỉ số hàng trong dữ liệu đã chuẩn bị. [Bảng chỉ số](summary.json) có hai loại probe, từng nguồn CEM và đối chứng. Chênh lệch chính là Mixed trừ Nano. Trong mục precision_mlp, chênh lệch là FP32 trừ BF16.
- [Expert](expert.npz), [simulator](sim.npz) và [precision](precision.npz) chứa các mảng dùng tính chỉ số. Trục probe theo thứ tự MLP, tuyến tính. Trạng thái theo thứ tự tác nhân x/y, khối x/y và góc radian. Các trường có hậu tố _real là kết quả giải mã từ ảnh đích thật. Hành động và ảnh đầu được lưu riêng trên GX10 trong results/inputs.npz.
- Mã nguồn cho [thu thập](../toy/pusht_physical.py), [đối chứng FP32](../toy/pusht_precision.py) và [tính chỉ số](../toy/pusht_physical_metrics.py). Từ thư mục dự án, chạy lại phép tổng hợp bằng `python toy/pusht_physical_metrics.py results_pusht_physical`.

Lệnh tái lập trong môi trường GX10 đã dùng:

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
run="$PWD/physical.afkpB3EC"
export PYTHONPATH="$run:$PWD/abcd.BMsTG3Kl/source:$PYTHONPATH"
dest=$(mktemp -d "$PWD/physical.XXXXXXXX")
"$PY" "$run/pusht_physical.py" --out "$dest/results"
"$PY" "$run/precision.EYY2tmK9/pusht_precision.py" --folder "$dest/results" --out "$dest/results/precision.npz"
```
