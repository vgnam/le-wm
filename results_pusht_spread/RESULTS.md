# Push-T · Kết quả pilot Static Spread trên GX10

**E duy trì bốn độ cong âm và bốn dương khi cho phép từng block tự đổi dấu. E có sai số vị trí khối T thấp nhất sau 100 bước. C phẳng là đối chứng quan trọng vì kết quả rất gần E và thời gian huấn luyện thấp hơn.** Chưa có bằng chứng rằng E vượt C nhất quán trên các đại lượng vật lý.

## Kiểm tra lượt huấn luyện

GX10 đã hoàn tất sáu nhánh A–F trong thư mục `~/projects/mixedwm/nano/spread1024.d4D6WBao`. Từng nhánh có checkpoint epoch 3, seed 1, batch 1.024 và tổng cộng 1.200 cập nhật. Cả sáu dùng predictor dự đoán dịch chuyển. A là đối chứng SIGReg phẳng trong pilot, khác NanoJEPA nguyên bản dự đoán trực tiếp latent tiếp theo.

[Cấu hình ban đầu](README.md) · [Validation theo checkpoint](validation.json) · [Ba phép đo vật lý bổ sung](physical.json)

| Nhánh | Regularizer và hình học | Độ cong cuối | MSE latent ↓ | Dự đoán / sao chép ↓ | Đảo action / đúng action | Hạng hiệu dụng | Giây train |
|---|---|---|---:|---:|---:|---:|---:|
| A | SIGReg phẳng | 8 bằng 0 | 0,03652 | 0,2492 | 4,01 | 62,15 | 73,6 |
| B | SIGReg tự do | 8 dương | 0,03518 | 0,2524 | 3,99 | 62,24 | 74,1 |
| C | LogDet phẳng | 8 bằng 0 | 0,00639 | **0,1744** | 4,69 | 62,07 | 60,6 |
| D | LogDet tự do | 8 dương | **0,00360** | 0,2004 | 3,84 | 62,07 | 54,6 |
| E | LogDet + Spread tự do | 4 âm, 4 dương | 0,00633 | 0,1791 | 4,58 | 61,99 | 124,8 |
| F | LogDet + Spread tổng bằng 0 | 4 âm, 4 dương | 0,00635 | 0,1760 | 4,65 | 62,02 | 127,2 |

Thời gian lấy tổng trường seconds của ba epoch, không gồm validation. Kiểm tra trên 45.807 chuyển tiếp thuộc 1.868 episode. Tỷ số lỗi dự đoán / sao chép của E cao hơn C 0,00474, khoảng bootstrap 95% [0,00379, 0,00567]. Cả sáu nhánh đều tăng lỗi khi xáo trộn action.

- **D có dấu hiệu co khoảng cách.** MSE sao chép theo geodesic chỉ bằng 38,2% MSE sao chép trong tiếp tuyến, so với 99,96% ở E. Một số block của D có chuẩn vector trung bình đến 9,36. Không thấy cắt vector đích trong validation. D có MSE latent thấp nhất nhưng sai số vị trí khối T lớn nhất ở cả năm horizon khi dùng MLP.
- **E có biến dạng trái dấu bù nhau.** Từ khởi tạo [−0,03, +0,03], các độ cong cuối là −0,02531, −0,01763, −0,01041, −0,00315, +0,00288, +0,00969, +0,01642 và +0,02442. Tổng độ biến dạng tuyệt đối là 0,013087, phần mất cân bằng chỉ còn 0,000125. Các block giữ dấu khởi tạo qua ba epoch. Kết quả cho thấy duy trì cấu trúc hai dấu, chưa cho thấy tự tìm được cấu trúc đó từ một khởi tạo khác.
- F có tổng biến dạng tuyệt đối 0,006022, với hai block gần phẳng. Ràng buộc tổng độ cong bằng 0 của F khác với regularizer Spread cân bằng chênh lệch khoảng cách.

## Ba phép đo trên checkpoint đã đóng băng

Chạy bổ sung tại `~/projects/mixedwm/nano/spread_eval.ioJBj6P7`. Mỗi mô hình dùng cùng 100.000 ảnh train để fit probe MLP và tuyến tính, 1.389 episode expert cùng 22.784 chuỗi simulator đã lưu thuộc 256 điểm đầu. Không cập nhật trọng số world model. Các bảng dưới dùng MLP, BF16 mặc định. Chi tiết định nghĩa trong [benchmark vật lý](../results_pusht_physical/README.md).

### 1. Sai số vị trí khối T trên quỹ đạo expert (px) ↓

| Nhánh | 5 bước | 10 bước | 25 bước | 50 bước | 100 bước |
|---|---:|---:|---:|---:|---:|
| A | 5,61 | **8,19** | 17,32 | 40,29 | 70,68 |
| B | **5,59** | 8,28 | **16,96** | 39,07 | 70,90 |
| C | 6,26 | 8,91 | 17,18 | 34,72 | 55,99 |
| D | 7,94 | 12,20 | 26,23 | 55,92 | 86,54 |
| E | 6,32 | 8,79 | 17,57 | **34,45** | **54,89** |
| F | 6,32 | 8,65 | 17,74 | 35,74 | 59,65 |

Ở 100 bước, E giảm 15,80 px so với A và 1,10 px so với C. Khoảng 95% cho E trừ C là [−2,10, −0,08] px. Với probe tuyến tính, chênh lệch E trừ C là −0,31 px và khoảng 95% [−0,88, +0,29] chứa 0. Tại 25 bước, sai số vị trí khối của E lớn hơn C 0,38 px, khoảng 95% [−0,03, +0,79]. Vị trí tác nhân ở 25 bước cũng kém C, 16,82 so với 15,30 px.

### 2. Tác động của hành động và 3. Độ nhạy

| Nhánh | MSE tác động CEM 30 ↓ | Cosine toàn trạng thái CEM 30 ↑ | Cosine khối T CEM 30 ↑ | Cosine σ=0,01 BF16 / FP32 ↑ | Cosine σ=0,1 BF16 ↑ |
|---|---:|---:|---:|---:|---:|
| A | 3,745 | 0,506 | 0,158 | 0,340 / 0,505 | 0,507 |
| B | 3,646 | 0,505 | **0,174** | 0,327 / 0,511 | 0,509 |
| C | 3,691 | 0,546 | 0,089 | 0,337 / 0,539 | **0,542** |
| D | 4,099 | 0,490 | 0,087 | 0,188 / 0,493 | 0,471 |
| E | 3,546 | 0,549 | 0,093 | 0,343 / 0,537 | 0,532 |
| F | **3,544** | **0,550** | 0,085 | 0,358 / 0,538 | 0,537 |

Ở vòng 30, E và F có MSE thấp hơn C về số học nhưng cả hai khoảng 95% đều chứa 0. So với A, E dự đoán tốt hơn chênh lệch vị trí tác nhân (12,28 so với 15,70 px) nhưng kém hơn cho khối T (18,42 so với 16,71 px). Vì vậy điểm tổng hợp cao hơn chưa cho thấy khả năng dự đoán thao tác đẩy tốt hơn. Ở nhiễu nhỏ, FP32 giúp tất cả các nhánh, đặc biệt là D.

## Giới hạn và quyết định thí nghiệm

Nếu ưu tiên kiểm chứng đóng góp của Spread, nên ghép E với C ở cùng ngân sách và nhiều seed, giữ thêm A để đối chiếu với SIGReg. Nếu muốn tách riêng hiệu quả của độ cong dưới cùng regularizer, C là mốc phẳng tương ứng vì Spread bằng 0 khi mọi block phẳng. Các khoảng trên dùng 2.000 lần bootstrap ghép cặp theo episode, chưa hiệu chỉnh cho nhiều phép so sánh và không đo biến thiên giữa seed train. Chưa đánh giá planning success. Không so trực tiếp các số pilot với [lượt 30 epoch](../results_pusht_curvature/README.md).

[Script bổ sung](../toy/pusht_spread_physical.py) dùng các trạng thái đích simulator đã lưu, không tạo lại phương án CEM. Trong physical.json, khóa C_E báo cáo cặp C và E, delta là E trừ C. Các mảng dự đoán từng nhánh nằm trong thư mục results của lượt đánh giá trên GX10.

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
export PYTHONPATH="$PWD/spread1024.d4D6WBao/source:$PWD/curvature.gxsSnsGk/v2:$PWD/abcd.BMsTG3Kl/source:$PYTHONPATH"
dest=$(mktemp -d "$PWD/spread_eval.XXXXXXXX")
"$PY" spread_eval.ioJBj6P7/pusht_spread_physical.py --root spread1024.d4D6WBao/runs \
  --bank physical.afkpB3EC/results --out "$dest/results"
```
