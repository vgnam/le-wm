# Push-T trên GX10 với batch 1024

## Thiết kế thí nghiệm

- NanoJEPA, ảnh 64 × 64, latent 64 chiều chia thành 8 factor bằng nhau.
  Mỗi bước dự đoán cách 5 frame, với 5 action hai chiều. Huấn luyện từ đầu
  bằng seed 1 và cùng thứ tự batch. Dùng split theo episode của NanoJEPA.
- Mỗi cấu hình chạy 3 epoch. Mỗi epoch dùng 400 batch gồm 1.024 chuyển
  tiếp, bỏ 406 mẫu cuối sau khi xáo 410.006 mẫu train. AdamW dùng learning
  rate đỉnh 0,001, warmup 1 epoch rồi giảm cosine, weight decay 0,05.
  Mạng dùng bf16 autocast, phần tính loss dùng float32.
- Giữ nguyên MSE geodesic dự đoán bước kế tiếp, chia cho 64. Cả sáu cấu
  hình dùng cùng kiến trúc predictor dự đoán bước dịch chuyển từ latent
  hiện tại. Ở không gian phẳng đây là phép cộng vector.
- SIGReg dùng 1.024 phép chiếu và trọng số 0,025. LogDet dùng trọng số
  0,025 và ridge 0,001. Spread dùng trọng số 1 theo
  [định nghĩa tĩnh](../STATIC_SPREAD.md). Tính riêng cho hai batch latent
  đầu và cuối rồi lấy trung bình. Mỗi batch xét đủ 1.048.576 cặp có thứ tự
  kể cả đường chéo. Lấy trị tuyệt đối sau khi cộng các factor.
- Các nhánh học độ cong bắt đầu với cùng 4 giá trị âm và 4 giá trị dương
  cách đều từ −0,03 đến 0,03, giới hạn trị tuyệt đối 0,1. F áp đặt tổng
  curvature bằng 0. B, D và E cho phép các dấu thay đổi độc lập.

## Cách đọc chỉ số

MSE là trung bình bình phương khoảng cách geodesic trên mỗi chiều. Mỗi
encoder tự học thang đo và hình học riêng. Tỷ số MSE dự đoán trên MSE khi
sao chép latent hiện tại đo phần sai số còn lại so với mốc sao chép của
chính mô hình đó. Tỷ số dưới 1 cho thấy predictor tốt hơn sao chép.
Tỷ số này vẫn phụ thuộc vào biểu diễn và độ dễ dự đoán của từng latent.

Hạng hiệu dụng là exp của entropy phổ covariance đã chuẩn hóa trong
không gian tiếp tuyến tại gốc. Dùng toàn bộ latent đích của tập validation
để tính phổ. Với Spread, dùng 4 batch validation 1.024 mẫu sau một phép
xáo cố định, tính trung bình cả $|\sum_j b_j|/D$ và $\sum_j |b_j|/D$.
Giá trị thứ hai cho biết mức co và giãn trước khi chúng bù trừ cho nhau.

## Chạy lại

Trong thư mục NanoJEPA trên GX10 có `env.sh`, dữ liệu `pusht_data/pusht64`
và checkpoint tham chiếu `runs_pusht_nano/pusht_s1/model.pt`, đặt `src`
trỏ tới thư mục chứa mã nguồn. Checkpoint tham chiếu chỉ dùng để đối
chiếu cấu hình, kích thước mạng và thống kê action.

```bash
source ./env.sh
src="$HOME/projects/mixedwm/nano/spread1024.d4D6WBao/source"
export PYTHONPATH="$src:$PYTHONPATH"
work=$(mktemp -d "$PWD/spread1024.XXXXXXXX")
bash "$src/toy/pusht_spread_pilot.sh" "$work/runs" > "$work/queue.log" 2>&1
"$PY" -m toy.eval_pusht_spread "$work/runs"
```

Mã nguồn gồm [regularizer](../toy/static_spread.py), [trainer](../toy/pusht_curvature.py),
[lịch chạy](../toy/pusht_spread_pilot.sh), [kiểm tra checkpoint](../toy/eval_pusht_spread.py)
và [kiểm thử](../tests/test_static_spread.py).
