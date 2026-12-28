# Grid9 L3 Push · Xếp hạng chuỗi hành động trên GX10

**E đọc được vị trí khối từ ảnh thật, nhưng chất lượng xếp hạng giảm mạnh khi phải dự đoán qua 8 bước.** Khi đọc ảnh cuối thật bằng linear probe, Spearman đạt 0,777. Với latent do E dự đoán từ hành động liên tục của CEM, chỉ số này còn 0,030. Đổi khoảng cách geodesic sang Euclidean gần như giữ nguyên thứ tự của E.

![Ba cách tạo latent cuối cho cùng các chuỗi hành động](ranking.png)

[Bảng đầy đủ, từng seed và khoảng tin cậy](summary.json) · [Hình vector](ranking.svg) · [Checkpoint và thông số](raw/metadata.json) · [Planning vòng kín trước đây](../results_grid9_e32/README.md)

## Bốn cách xếp hạng

Mỗi bài và seed có 400 phương án ở vòng CEM cuối, gồm 200 từ NanoJEPA và 200 từ E. Cả bốn cách chấm cùng một tập. Điểm chuẩn là khoảng cách Manhattan từ **khối** sau 8 bước mô phỏng đến ô đích. Vị trí agent không tham gia điểm chuẩn.

| Mô hình và cost | Spearman ↑ | Recall@20 ↑ | Regret (ô) ↓ | Chọn được phương án tối ưu trong tập ↑ |
|---|---:|---:|---:|---:|
| NanoJEPA D64 · Euclidean² | **0,2152** | **10,99%** | **1,280** | **28,7%** |
| E D32 · Euclidean² | 0,0162 | 5,38% | 1,613 | 12,7% |
| E D32 · geodesic² | 0,0162 | 5,41% | 1,607 | 13,3% |
| E D32 · linear probe, L1 khối | 0,0298 | 4,68% | 1,800 | 9,3% |
| Chọn ngẫu nhiên, kỳ vọng | 0 | 5,00% | 1,802 | — |

- So với NanoJEPA, E geodesic thấp hơn 0,199 về Spearman, khoảng bootstrap 95% [−0,249, −0,151]. Recall@20 thấp hơn 5,58 điểm phần trăm [−7,09, −4,10]. Regret cao hơn 0,327 ô [+0,113, +0,560].
- Hai cost Euclidean và geodesic của E có tương quan thứ hạng 0,999974 và chọn cùng chỉ số thấp nhất ở 149/150 cặp bài–seed. Khi thay geodesic bằng probe, Spearman đổi +0,014 [−0,012, +0,040] và regret đổi +0,193 ô [−0,027, +0,407]. Chưa thấy lợi ích rõ từ thay cost đơn thuần.
- 140/150 tập có ít nhất một chuỗi kết thúc đúng ô đích. NanoJEPA chọn được chuỗi như vậy ở 27,3% số tập, E geodesic 12,7%. Đây là phép chọn một chuỗi trọn vẹn ở lần lập kế hoạch đầu. CEM thật cập nhật trung bình các elite và MPC lập kế hoạch lại sau mỗi bước. Không thể đồng nhất các số này với tỷ lệ thành công khi chạy MPC 25 bước.

## Kiểm tra ảnh hưởng của rollout

Giữ nguyên các phương án, cùng ảnh đầu, ảnh đích và kết quả simulator. Mỗi ô là **Spearman / Recall@20 / regret**.

| Cách chấm | Hành động liên tục như planner | Bước đi rời rạc được thực thi | Mã hóa ảnh cuối thật |
|---|---:|---:|---:|
| NanoJEPA | 0,215 / 11,0% / 1,280 | 0,486 / 40,4% / 0,187 | 0,603 / 48,8% / 0,027 |
| E Euclidean | 0,016 / 5,4% / 1,613 | 0,153 / 11,1% / 1,400 | 0,588 / 45,0% / 0,087 |
| E geodesic | 0,016 / 5,4% / 1,607 | 0,153 / 11,0% / 1,400 | 0,588 / 45,0% / 0,087 |
| E probe | 0,030 / 4,7% / 1,800 | 0,134 / 5,7% / 1,673 | 0,777 / 46,4% / 0,093 |

**Bước đi thực thi.** Planner đưa vector liên tục đã chuẩn hóa vào world model. Grid9 đổi lại đơn vị, chặn biên rồi chọn đứng yên hoặc một trong bốn hướng. Khi đưa chính bước đi rời rạc đã chuẩn hóa lại vào predictor, Spearman của E geodesic tăng 0,137 [0,106, 0,167]. NanoJEPA tăng 0,271 [0,241, 0,301]. Đây là đánh giá lại tập đã lưu, chưa chạy CEM từ đầu với cách chuyển đổi mới.

**Ảnh cuối thật.** Bỏ qua predictor bằng cách render trạng thái cuối từ simulator rồi mã hóa. Khi đó probe của E xếp hạng toàn tập tốt hơn geodesic 0,189 [0,145, 0,233] về Spearman. Regret của probe vẫn gần geodesic, chênh +0,007 ô [−0,060, +0,073]. Kết quả gợi ý nên kiểm tra sai số động lực học và thứ tự hành động gần thời điểm tiếp xúc trước khi thay metric. Đối chứng ảnh thật cần thông tin simulator nên chỉ dùng để chẩn đoán.

## Kiểm tra theo nguồn phương án

Spearman ở lần lập kế hoạch đầu, chấm từng nhóm 200 chuỗi riêng. Tương quan trong từng nhóm và trên tập gộp có thể khác do cách hai nguồn được xếp xen kẽ.

| Nguồn | NanoJEPA | E Euclidean | E geodesic | E probe |
|---|---:|---:|---:|---:|
| Vòng 1 chung | 0,069 | 0,057 | 0,057 | 0,071 |
| Vòng 5 từ NanoJEPA | 0,162 | 0,073 | 0,073 | 0,029 |
| Vòng 5 từ E | 0,148 | 0,065 | 0,065 | 0,065 |

## Thiết kế và kiểm tra

- Dùng nguyên checkpoint L3 epoch 30, seed train 1, 2, 3. NanoJEPA D64 khoảng 4M tham số, E D32 khoảng 1,3M. Khác biệt về kiến trúc và quy mô giới hạn kết luận về tác động riêng của độ cong.
- Cùng 50 bài Grid9 L3 cũ, seed task và CEM bằng 0, walk 12, min distance 2, horizon 8, 200 mẫu, top 20, 5 vòng. Lưu các phương án trước khi lọc elite ở vòng 1 và vòng 5. Chấm 60.000 lượt chuỗi cho tập gộp vòng 5 và 30.000 lượt vòng 1, có lặp giữa seed. Đã kiểm tra điểm gốc khớp cost trong CEM, vòng 1 giống nhau và mô phỏng lại độc lập đúng cả vị trí agent và khối của 90.000 lượt.
- Với mỗi E, hồi quy tuyến tính từ latent đã chuẩn hóa tới hàng/cột của khối. Fit trên 51.196 ảnh train sau khi loại mọi trạng thái trùng ảnh đầu hoặc ảnh đích của 50 bài. Cả latent dự đoán lẫn latent goal cùng qua probe. Không dùng tọa độ đích thật để chấm phương án của probe. Lỗi L1 trung bình trên 5.900 ảnh validation là 0,612 ô.
- Spearman dùng hạng trung bình cho các giá trị đồng hạng. Tất cả tập đều có biến thiên. Recall@20 là tỷ lệ giao giữa hai tập top 20, lấy kỳ vọng khi phá hòa ngẫu nhiên độc lập ở ngưỡng. Vì nhiều chuỗi đưa khối đến cùng ô, ngay cả dùng đúng khoảng cách thật để xếp hạng cũng đạt trung bình 52,28% theo quy tắc này. Regret là khoảng cách thật của chuỗi được chọn trừ khoảng cách nhỏ nhất trong tập, tính trung bình nếu có nhiều chuỗi đồng hạng nhất. Giá trị 0 là tối ưu.
- Tính từng chỉ số cho mỗi bài và seed rồi lấy trung bình. Khoảng 95% dùng 10.000 lần bootstrap ghép cặp theo 50 bài, giữ ba seed của mỗi bài cùng nhau. Khoảng này chưa đo hết biến thiên giữa các lần train và chưa điều chỉnh nhiều phép so sánh.

## Tái lập

GX10 lưu script và dữ liệu tại `~/projects/mixedwm/nano/rankingL3.jINp3tXz`. [Script thu thập](../toy/grid9_l3_ranking.py) dùng mã huấn luyện đã lưu của E. Từ thư mục gốc repo, chạy `python results_grid9_l3_ranking/summarize.py` rồi `python results_grid9_l3_ranking/plot.py` để tái tạo bảng và hình từ [các mảng đã lưu](raw/).

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
export HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/grid9E32.YsqaIwTS/source:$PYTHONPATH"
d=$(mktemp -d "$PWD/rankingL3.XXXXXXXX")
"$PY" -B -u rankingL3.jINp3tXz/grid9_l3_ranking.py \
    --root "$PWD/grid9E32.YsqaIwTS/runs" --out "$d/results"
```
