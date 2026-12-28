# Grid9 L3 Push với checkpoint E D32 đóng băng

Mỗi ô seed là số bài giải được trên 50 bài, dùng lại cùng bộ đề seed 0 ở cả ba checkpoint. CEM liên tục lấy từ [kết quả E gốc](../results_grid9_e32/README.md). Các bản còn lại dùng cùng checkpoint epoch 30 và cùng giao thức CleanJepa, 25 bước, lập kế hoạch lại sau mỗi bước, horizon 8. Không train thêm.

| Cấu hình | Seed 1 | Seed 2 | Seed 3 | Thành công |
|---|---:|---:|---:|---:|
| CEM liên tục | 24 | 24 | 19 | 44,7% |
| Beam | 4 | 3 | 3 | 6,7% |
| Beam + trọng số | 4 | 3 | 3 | 6,7% |
| Beam + bộ nhớ | 18 | 23 | 14 | 36,7% |
| Beam + cả hai | 16 | 20 | 14 | 33,3% |
| CEM rời rạc | 22 | 23 | 17 | 41,3% |
| CEM rời rạc + trọng số | 23 | 23 | 18 | 42,7% |
| CEM rời rạc + bộ nhớ | 27 | 35 | 24 | 57,3% |
| CEM rời rạc + cả hai | 28 | 34 | 28 | 60,0% |

Với CEM rời rạc, thêm bộ nhớ vào bản cơ bản tăng 16,0 điểm phần trăm, khoảng bootstrap 95% từ +8,0 đến +24,0. Thêm trọng số vào bản có bộ nhớ tăng 2,7 điểm, khoảng từ −2,7 đến +8,0. Bản đầy đủ tăng 15,3 điểm so với CEM liên tục, khoảng từ +8,0 đến +22,7. Lấy lại mẫu theo 50 bài 10.000 lần bằng NumPy default_rng(0), giữ cùng lúc ba seed và các cấu hình của mỗi bài. Các khoảng này chỉ mô tả bộ thử hiện tại. Chưa điều chỉnh lựa chọn nhiều cấu hình, biến thiên do seed train hay ngẫu nhiên của planner.

[Planner](../toy/grid9_beam.py) dùng năm hành động Grid9 đã chuẩn hóa. Beam giữ tối đa 50 nhánh cho từng hành động đầu, 5.780 lượt dự đoán chuyển trạng thái mỗi lần lập kế hoạch. CEM rời rạc dùng 200 mẫu × 5 vòng × 8 bước như ngân sách CEM liên tục. Với mỗi bước, 90% phân phối mới lấy từ tần suất của 20 chuỗi tốt nhất, 10% chia đều trên các hành động được phép. Hành động đầu do nhóm 20 chuỗi cuối bỏ phiếu.

Bộ nhớ ưu tiên hành động ít thử nhất khi quay lại cùng latent quan sát trong một episode. Trọng số dựa vào sai số dự đoán một bước so với độ dịch chuyển quan sát được trong từng block. Thử nghiệm này chưa cô lập đóng góp của độ cong. Cần đối chứng cùng checkpoint với phép tính phẳng ở nhánh chọn hành động, và một world model phẳng cùng quy mô.

## Chạy lại trên GX10

Đặt hai file [planner](../toy/grid9_beam.py) và [đánh giá](../toy/eval_grid9_beam.py) trong thư mục toy của thư mục thử nghiệm. Các tệp JSON trong thư mục này được lấy từ beamL3.lnb9QLHE/results trên GX10.

~~~bash
cd ~/projects/mixedwm/nano
source env.sh
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/beamL3.lnb9QLHE:$PWD/grid9E32.YsqaIwTS/source:$PYTHONPATH"
"$PY" -B -u beamL3.lnb9QLHE/toy/eval_grid9_beam.py \
  --root grid9E32.YsqaIwTS/runs --out "$(mktemp -d)" \
  --variants cem beam adaptive memory both cat cat_adaptive cat_memory cat_both
~~~
