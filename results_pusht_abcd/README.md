# Push-T Goal 25 trên GX10

**Full Local PCA làm giảm tỷ lệ thành công ở cả hai checkpoint.** Chưa mở rộng sang Goal 50, Goal 100 hay seed khác. Các số liệu dưới đây chỉ áp dụng cho hai checkpoint seed 1 và 50 task của seed đánh giá 42.

## Kết quả chính

| Nhánh | Checkpoint | Phép chiếu | Thành công | Tỷ lệ | ms/lần lập kế hoạch | Rank trung bình / 64 |
|---|---|---|---:|---:|---:|---:|
| A | NanoJEPA SIGReg | Không | 45/50 | 90% | 756,7 | — |
| B | NanoJEPA SIGReg | Full PCA | 22/50 | 44% | 1.469,9 | 7,21 |
| C | Mixed Running D64 | Không | 26/50 | 52% | 689,9 | — |
| D | Mixed Running D64 | Full PCA | 14/50 | 28% | 1.875,8 | 4,13 |

| So sánh | Chênh lệch (điểm %) | Chỉ PCA thành công | Chỉ baseline thành công | Cả hai thành công | Cả hai thất bại | McNemar exact hai phía |
|---|---:|---:|---:|---:|---:|---:|
| B so với A | −46 | 1 | 24 | 21 | 4 | 0,00000155 |
| D so với C | −24 | 1 | 13 | 13 | 23 | 0,001831 |

Mỗi kiểm định dùng số cặp bất đồng trên cùng 50 task. Giá trị p chưa hiệu chỉnh cho nhiều phép thử. Kiểm định này không đo biến thiên giữa các lần huấn luyện.

Đã đọc lại hai tệp kết quả cũ trên GX10. [NanoJEPA](previous-nano.json) đạt 46/50, [Running](previous-running.json) đạt 28/50. Theo thứ tự task của evaluator, A mất task 12 và C mất task 15, 20 (đếm từ 1). Các tệp cũ không lưu ID từng task. Cấu hình, seed chọn task và số task khớp, nhưng không thể xác minh độc lập từng ID cũ. Hai lần chạy cho kết quả gần nhau, chưa xác định nguyên nhân chênh lệch nhỏ.

Độ trễ là thời gian trung bình mỗi lần gọi CEM cho cả batch task còn hoạt động, không bao gồm khâu fit PCA. Tỷ số B/A là 1,94 và D/C là 2,72. GPU GB10 có tác vụ khác khi bắt đầu đo và kích thước batch ở lần lập kế hoạch sau phụ thuộc số task đã thành công. Không thể quy toàn bộ chênh lệch cho riêng chi phí tính PCA.

## Chẩn đoán bằng simulator

[Script riêng](../toy/pusht_cem_diagnostic.py) chạy lại lần lập kế hoạch đầu trên cùng 50 task. Với mỗi mô hình, lấy 32 phương án đầu trong 300 mẫu trước khi chọn elite ở vòng 1, 10, 30. Vòng 1 có cùng phương án ở hai nhánh, đã kiểm tra bằng so sánh tensor. Các vòng sau giữ riêng tập do baseline và PCA sinh ra. Cả hai cách dự đoán cùng chấm từng tập. Phát lại thêm chuỗi hành động expert từ HDF5 và kế hoạch trung bình cuối mà CEM trả về. Mỗi mô hình có 8.150 chuỗi, mỗi chuỗi 25 bước. Không dùng kết quả simulator để lập kế hoạch.

Kiểm tra phát lại ở [lần chạy chính thức](diagnostic-4uVtu232.json) cho thấy ảnh render ban đầu khớp từng pixel với môi trường đang chạy. Sau 25 bước, sai lệch vị trí tác nhân và khối T tối đa bằng 0 pixel trên 12, 31, 33 và 43 task còn hoạt động tương ứng ở A, B, C, D của lần chẩn đoán. Ảnh HDF5 mà planner nhận lúc bắt đầu có sai khác trung bình khoảng 0,46–0,47 mức màu so với ảnh render tại chỗ. Bản chẩn đoán sơ bộ VbgnYX79 bỏ qua hai bước vật lý trong reset, nên không dùng số liệu đó để kết luận.

### Sai số và phân phối hành động

Sai số là trung bình bình phương chuẩn Euclid của chênh lệch latent chia cho tổng phương sai latent đầu của 50 task, riêng từng mô hình. Đích là ảnh simulator sau 25 bước, kể cả khi đã chạm mục tiêu trước đó. Cột PCA dùng phép chiếu sau cả 5 bước dự đoán. So sánh theo hàng vì mỗi tập phương án khác nhau.

| Mô hình | Chuỗi hành động | Gốc | PCA |
|---|---|---:|---:|
| NanoJEPA | Expert phát lại | 0,0351 | 0,1225 |
| NanoJEPA | CEM vòng 1 | 0,0953 | 0,2057 |
| NanoJEPA | CEM vòng 30 của A | 0,2056 | 0,3029 |
| NanoJEPA | CEM vòng 30 của B | 0,2784 | 0,4525 |
| Running | Expert phát lại | 0,0133 | 0,0479 |
| Running | CEM vòng 1 | 0,0977 | 0,3007 |
| Running | CEM vòng 30 của C | 0,0923 | 0,1227 |
| Running | CEM vòng 30 của D | 0,1231 | 0,3168 |

Sai số gốc trên các phương án vòng 30 do baseline sinh cao gấp khoảng 5,9 lần (NanoJEPA) và 6,9 lần (Running) so với expert phát lại. Các tập này bắt đầu từ cùng task. Đây là dấu hiệu sai số phụ thuộc phân phối hành động, chưa chứng minh một nguyên nhân duy nhất. Các chuỗi expert ở đây khác mẫu held-out trong phép đo trước.

### Thứ hạng hành động

Spearman ρ giữa chi phí dự đoán và chi phí latent tính từ ảnh đích thực tế sau khi phát lại. Tính riêng trong mỗi task, rồi lấy trung bình 50 task. Mỗi ô ghi giá trị gốc → PCA.

| Tập phương án | Vòng 1 | Vòng 10 | Vòng 30 |
|---|---:|---:|---:|
| A | 0,747 → 0,649 | 0,676 → 0,494 | 0,474 → 0,251 |
| B | Như A | 0,657 → 0,475 | 0,593 → 0,249 |
| C | 0,820 → 0,723 | 0,558 → 0,426 | 0,337 → 0,174 |
| D | Như C | 0,588 → 0,419 | 0,400 → 0,217 |

Kiểm tra thêm bằng khoảng cách trạng thái cuối đến goal, lấy tổng bình phương sai lệch vị trí chia cho 20² và bình phương sai lệch góc tuần hoàn chia cho (π/9)². Ở vòng 30 của A và C, ρ lần lượt giảm 0,531 → 0,260 và 0,318 → 0,158. Đây là chỉ số chẩn đoán, không thay goal cost hay tiêu chí thành công. So sánh A và C ở vòng 30 cần lưu ý mỗi mô hình đã thu hẹp tìm kiếm vào tập phương án khác nhau.

### Sai số do xấp xỉ mặt phẳng

Áp dụng [đẳng thức hình học](../LOCAL_GEOMETRY.md) đúng một lần ở đầu ra bước 5 của predictor gốc trên các phương án vòng 30 của baseline. Cả hai số hạng dùng chung mặt phẳng do dự đoán chọn và cùng hệ số chuẩn hóa. Đã kiểm tra đẳng thức theo từng mẫu ở bước 1 và 5.

| Mô hình | Năng lượng sai số pháp tuyến loại được | Sai số xấp xỉ mặt phẳng | Tỷ lệ mẫu giảm sai số khi chiếu một lần |
|---|---:|---:|---:|
| NanoJEPA | 0,0890 | 0,1312 | 23,9% |
| Running | 0,0317 | 0,0502 | 70,3% |

Ở cả hai mô hình, sai số xấp xỉ trung bình lớn hơn phần loại được. Với Running, phép chiếu cuối giúp đa số mẫu nhưng các ca xấu kéo trung bình lên. Khi chiếu sau mọi bước, sai số trung bình trong task giảm ở 3/50 task NanoJEPA và 21/50 task Running trên cùng các tập vòng 30. Rank PCA thấp chỉ mô tả lượng phương sai giữ lại trong các lân cận đã chọn. Các số liệu chưa phân biệt được tác động riêng của chọn nhầm lân cận, độ cong hay cắt bỏ hướng có phương sai thấp.

## Tái lập

- [Kết quả A/B/C/D theo task](summary-1798251800397973400.json) được tạo bằng [script gốc](../toy/pusht_abcd.py). Thư mục GX10 là `~/projects/mixedwm/nano/abcd.BMsTG3Kl`. Bản chẩn đoán cuối nằm trong `diagnostic.4uVtu232` bên dưới.
- Dùng lại hai checkpoint seed 1 trên GPU GB10, PyTorch 2.14.1+cu130. CleanJepa CEM dùng 300 phương án, top 30, 30 vòng, horizon 5, mỗi block 5 hành động, budget 50 bước và chi phí bình phương khoảng cách latent cuối tới goal.
- Fit PCA riêng cho mỗi encoder từ cùng 40.000 hàng train không thuộc episode đánh giá. Lấy 512 anchor, 128 láng giềng, giữ 95% phương sai, α = 1. Không cập nhật trọng số.

Từ PowerShell tại thư mục dự án, chạy lại thí nghiệm chính bằng `python -B toy/pusht_abcd.py --gx10 --out results_pusht_abcd`. Để chạy lại chẩn đoán trên GX10 với bản nguồn đã lưu, dùng thư mục kết quả mới như sau.

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
run="$PWD/abcd.BMsTG3Kl"
export PYTHONPATH="$run/source:$PYTHONPATH"
dest=$(mktemp -d "$run/diagnostic.XXXXXXXX")
"$PY" -u "$run/diagnostic.4uVtu232/pusht_cem_diagnostic.py" --summary "$run/summary.json" --out "$dest/result.json"
```
