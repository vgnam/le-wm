# MixedWM nên học hình học của quan hệ nào?

Khảo sát có chọn lọc về representation learning, mixed curvature và world model. Phần 1–2 tổng hợp bằng chứng. Phần 3–5 là đề xuất nghiên cứu cho MixedWM, chưa có kết quả thực nghiệm. Các nguồn ghi là preprint được dùng để đối chiếu ý tưởng.

**Câu hỏi chính.** Với cùng một ngân sách latent, liệu các thành phần có độ cong khác nhau có giúp bảo toàn sự khác biệt giữa những tương lai mà hành động có thể tạo ra?

## 1. Điều kết quả hiện tại cho phép kết luận

Trên [Grid9, ba seed](results_grid9_k12/README.md), K=2 giải được 560/900 lượt, K=1 giải được 556/900. Khoảng bootstrap ghép cặp 95% cho chênh lệch là −3,2 đến +4,2 điểm phần trăm. Trong 65 lượt K=2 giải thêm so với NanoJEPA 1,3M, 58 lượt đến từ L3 Push. Mỗi level có 50 bài lặp qua ba seed train. Đối chứng trong bảng là NanoJEPA, chưa có phép so trực tiếp với mọi phương pháp dùng LeJEPA.

- **Đọc được một biến từ latent** là bằng chứng encoder giữ thông tin về biến đó. Linear probe tốt vẫn có thể đi cùng với khoảng cách kém vì các chiều khác chi phối độ lớn của khoảng cách.
- **Bảo toàn biến đó sau rollout** là một yêu cầu khác. Cần dùng cùng bộ đọc đã học trên trạng thái thật để so sánh trạng thái thật và trạng thái dự đoán ở từng horizon.
- **Khoảng cách có ý nghĩa hành vi** đòi hỏi xác định quan hệ nào cần bảo toàn. Hai trạng thái có tương lai tương tự dưới cùng hành động và hai trạng thái dễ đi từ cái này sang cái kia là hai quan hệ khác nhau.

[K=2 khởi tạo hai độ cong trái dấu](results_grid9_k12/METHOD.md), K=1 khởi tạo phẳng. [Spread](toy/static_spread.py) lấy trị tuyệt đối sau khi cộng các độ lệch có dấu. Các đóng góp có thể triệt tiêu. Cả 18 checkpoint K=2 giữ hai dấu ban đầu, còn K=1 gần phẳng. Số token và chiều mỗi token cũng thay đổi. Các quan sát này chưa xác định được mỗi factor đại diện cho cái gì, hoặc dấu nào cần thiết.

## 2. Các dòng nghiên cứu và bài học cho MixedWM

### A. Từ quan hệ quan sát được đến độ cong

| Công trình | Tín hiệu học | Điểm có thể chuyển sang MixedWM |
|---|---|---|
| [Gu và cộng sự, ICLR 2019](https://openreview.net/pdf?id=HJxeWnCcF7) | Xấp xỉ khoảng cách trên đồ thị bằng tích các không gian cong. Dùng cấu trúc đồ thị để gợi ý số thành phần và số chiều. | Xác định một khoảng cách đích độc lập với encoder, rồi mới hỏi hình học nào gây ít biến dạng. Số bước giữa hai frame của một random walk có thể dài hơn đường đi ngắn nhất rất nhiều. |
| [Mixed-curvature VAEs, Skopek và cộng sự](https://arxiv.org/abs/1911.08411) | Xây dựng phân phối xác suất trên các thành phần Euclidean, spherical và hyperbolic. Có biến thể học độ cong. | Học tham số độ cong và học ý nghĩa từng thành phần là hai vấn đề riêng. Mục tiêu sinh dữ liệu có thể giữ cả những chi tiết không ảnh hưởng đến hành động. |
| [Switch Spaces](https://arxiv.org/abs/2102.08688) và [Weighted-PM](https://arxiv.org/abs/2307.04514) | Một hướng chọn thưa các thành phần theo mẫu, hướng kia học mức đóng góp của từng thành phần vào khoảng cách. | Cho phép một quan hệ dùng vài factor. Cần so với cùng cơ chế chọn trên các factor phẳng để tách lợi ích từ trọng số. |
| [SelfMGNN](https://arxiv.org/abs/2112.05393) và [Curve Your Attention](https://arxiv.org/abs/2309.04082) | SelfMGNN tạo tín hiệu tương phản ở nhiều góc nhìn hình học. Curve Your Attention gắn hình học với các head xử lý thông tin. | Một loss trên tổng khoảng cách có thể che đi việc một thành phần thừa. Cần biết mỗi thành phần đóng góp cho quan hệ nào. |

### B. Yếu tố biến thiên và hình học của từng yếu tố

**[GEOMANCER, Pfau và cộng sự](https://arxiv.org/abs/2006.12982)** khai thác cách các không gian con tiếp tuyến biến đổi khi di chuyển trên manifold. Kết quả khôi phục phân rã cần biết metric thật và các giả định về vận chuyển song song trên từng thành phần. Khó áp trực tiếp vào ảnh Grid9 rời rạc vì chính metric còn đang cần học.

**[Fumero và cộng sự, ICML 2021](https://proceedings.mlr.press/v139/fumero21a.html)** dùng các cặp quan sát có chung ít nhất một yếu tố sinh dữ liệu, dù chưa biết yếu tố nào. Với Push, có nhiều đoạn agent di chuyển trong khi khối đứng yên. Những đoạn đó có thể cho tín hiệu về yếu tố chung. Nếu dùng tọa độ khối từ simulator để chọn cặp, phải ghi nhận đây là giám sát bổ sung. Tự động coi mọi cặp kế tiếp là cùng trạng thái khối sẽ làm sai ngay ở các lần đẩy.

**[Ge và cộng sự, CVPR 2023](https://arxiv.org/abs/2212.00653)** dùng loss Euclidean cho sự tương đồng giữa vật thể và loss hyperbolic cho quan hệ cấu thành giữa cảnh và vật thể. Đây là ví dụ rõ về cách giao cho mỗi hình học một quan hệ cụ thể. Nó cũng cho thấy cần phân biệt việc dùng hai loss hình học với việc chứng minh dữ liệu nằm trên một tích manifold.

### C. Trạng thái nào đủ cho điều khiển?

**[Predictive Representations of State, Littman, Sutton và Singh](https://papers.neurips.cc/paper/1983-predictive-representations-of-state.pdf)** mô tả trạng thái bằng dự đoán kết quả của các phép thử gồm hành động và quan sát tương lai. Hai lịch sử chỉ cần phân biệt nếu có phép thử cho kết quả khác nhau. Một bộ phép thử hữu hạn do ta chọn có thể bỏ sót sự khác biệt quan trọng.

**[AC-State](https://arxiv.org/abs/2207.08229)** kết hợp dự đoán ngược hành động nhiều bước và giới hạn thông tin để bỏ nhiễu ngoại sinh. **[ACDF](https://arxiv.org/abs/2403.11940)** nêu phản ví dụ và thêm mô hình động lực thuận. Các bảo đảm trong bài dựa vào giả định cụ thể về động lực. Ở Grid9, nhiễu ảnh L2 và gió L5 đều nằm ngoài quyền điều khiển của agent. Gió làm thay đổi kết quả của hành động nên vẫn cần được suy ra từ lịch sử nếu có đủ bằng chứng.

**[Myers và cộng sự](https://arxiv.org/abs/2406.17098)** liên hệ successor features với khoảng cách thời gian có hướng trong môi trường ngẫu nhiên. Ở Push, đẩy khối vào góc có thể dễ hơn nhiều so với đưa nó ra. Geodesic đối xứng trên tích manifold không thể tự biểu diễn bất đối xứng đó. Ta có thể học độ tương đồng giữa hai phân phối tương lai bằng khoảng cách đối xứng và giữ chiều thời gian trong phép dự đoán có điều kiện.

### D. Các công trình gần với JEPA

| Công trình | Điểm trùng và khoảng còn mở |
|---|---|
| [GeoWorld, CVPR 2026](https://arxiv.org/abs/2602.23058) và [ProWorld, preprint](https://arxiv.org/abs/2608.01926) | GeoWorld đưa hình học hyperbolic vào dự đoán quy trình từ video. ProWorld dùng thứ tự tiến triển theo mục tiêu và phân biệt các tương lai dễ nhầm. Một mô hình dựa vào mục tiêu có tín hiệu khác với học từ hành động và video ngẫu nhiên. |
| [From Representation Learning to Reshaping Latent Geometry in World Models, preprint](https://arxiv.org/abs/2612.19374) | Tách khả năng giải mã trạng thái khỏi độ phù hợp của khoảng cách với chi phí đến đích. Đây là lý do nên kiểm tra metric ngay cả khi probe đã tốt. |
| [Branch-JEPA](https://arxiv.org/abs/2607.05238) và [MDN-VJEPA](https://arxiv.org/abs/2610.13956), preprint | Đã có mô hình dự đoán nhiều tương lai, xác suất và độ bất định. Muốn đóng góp về mixed curvature, cần chứng minh hình học mang lại giá trị khi giữ cùng họ phân phối dự đoán. |
| [Hyperbolic VAE via Latent Gaussian Distributions, NeurIPS 2023](https://arxiv.org/abs/2209.15217) | Dùng hình học Fisher của các Gaussian một chiều để xây dựng latent hyperbolic, có đánh giá mô hình môi trường. Đây là tiền lệ sát với hướng dùng độ bất định để định nghĩa hình học. |

## 3. Đề xuất chính — học sự khác biệt giữa các tương lai

Gọi $x$ là lịch sử quan sát và hành động đến hiện tại. Phép thử $u$ là một hành động đầu tiên, một quy tắc tiếp tục cố định và một horizon $h$. Gọi $Y$ là kết quả được đo bằng cùng một bộ mã cho mọi mô hình. Đặt $P_x^u=\Pr(Y_{t+h}\mid x,u)$. Với dữ liệu quan sát, đây là dự đoán có điều kiện. Diễn giải nhân quả đòi hỏi điều kiện về cách lấy hành động và độ phủ dữ liệu.

Ví dụ ở L3, hai ảnh có cùng vị trí khối nhưng agent đứng ở hai phía khác nhau. Một hành động có thể đẩy khối ở ảnh thứ nhất và chỉ di chuyển agent ở ảnh thứ hai. Nếu chỉ đọc vị trí khối thì hai ảnh tương đương. Nếu hỏi phân phối vị trí khối sau hành động thì cần tách chúng. Ở L2, thay đổi nền nên ít ảnh hưởng đến cùng câu hỏi đó về chuyển động của agent.

### Học quan hệ trước khi chọn dấu

1. **Xác định kết quả.** Một ứng viên tự giám sát là mã biến đổi học từ các đoạn video bằng cả dự đoán thuận lẫn ngược hành động. Cố định bộ mã trước khi so sánh các hình học và kiểm tra rằng nó còn phân biệt được các kết quả quan trọng. Dùng nhãn vật lý riêng cho chẩn đoán. Mã ảnh thô có thể giữ nhiễu. Chỉ mã hóa độ dịch chuyển có thể làm mất vị trí tuyệt đối.
2. **Đo độ khác nhau.** Dùng cùng phân phối tham chiếu $\nu_h$ trên các phép thử có dữ liệu hỗ trợ. Lấy $D_h^2(x,x')=\mathbb E_{u\sim\nu_h}H^2(P_x^u,P_{x'}^u)$ với $H^2(P,Q)=1-\int\sqrt{p q}$. Có thể ước lượng các phân phối bằng mô hình độc lập trên các episode khác. Đánh giá dự đoán của nó trên kết quả thật. Mỗi đoạn chỉ cho thấy một tương lai đã xảy ra, các hành động chưa thấy không phải mẫu âm.
3. **Nén các quan hệ vào cùng latent.** Cho $z_i(x)$ là factor thứ $i$. Xấp xỉ thứ tự gần xa do $D_h$ quy định bằng

$$
\widehat D_h^2(x,x')=\sum_{i=1}^{K} w_{hi}
\frac{d_{\kappa_i}^2(z_i(x),z_i(x'))}{s_i^2},
\qquad w_{hi}\geq 0,\quad \sum_i w_{hi}=1.
$$

Ở đây $s_i$ là thang khoảng cách điển hình trên tập train. Trọng số dùng chung theo horizon giúp đọc được quan hệ nào cần factor nào. Giữ loss JEPA để dự đoán trạng thái theo chiều hành động, thêm loss xếp hạng các bộ ba có chênh lệch lớn hơn sai số ước lượng. Cho phép độ cong bằng 0. Không gán trước dấu âm cho dài hạn hay dấu dương cho ngắn hạn.

So với [ghi chú về xác suất chuyển tiếp](PREDICTIVE_GEOMETRY.md), câu hỏi ở đây chuyển từ *ảnh ứng viên nào khớp dự đoán* sang *hai lịch sử nào dẫn đến cùng phân phối kết quả dưới nhiều phép thử*. Khoảng cách này phụ thuộc vào phép thử và bộ mã. Với các kết quả tất định tách rời, Hellinger có thể bão hòa ở 1 cho mọi cặp khác nhau. Khi đó cần kết quả ở nhiều mức chi tiết hoặc một quan hệ khác. Suy ra chi phí đi đến đích từ con số này là không có cơ sở.

## 4. Khi nào có lý do toán học cho cả hai dấu?

Có thể đặt một giả thuyết mạnh hơn nếu kết quả có hai phần đo được. Gọi $C$ là loại biến đổi và $R$ là một đại lượng liên tục bên trong loại đó. Ví dụ trong thao tác vật lý, ta có thể quan sát loại tiếp xúc và độ dịch chuyển theo một trục. Với Grid9 thuần rời rạc, cần kiểm tra trước liệu có đại lượng liên tục nào thực sự hữu ích.

Giả sử $P(C=m)=\pi_m>0$ và $R\mid C=m\sim\mathcal N(\mu_m,\sigma_m^2)$. Theo [hình học Fisher–Rao của phân phối categorical](https://arxiv.org/pdf/2304.14885#page=13), $2\sqrt{\pi}$ nằm trên phần dương của mặt cầu bán kính 2. Từ ba loại trở lên, không gian này có độ cong tiết diện $+1/4$. Hai loại chỉ cho một cung một chiều. Với [Gaussian một chiều có cả trung bình và độ lệch chuẩn thay đổi](https://arxiv.org/abs/2209.15217), metric là $(d\mu^2+2d\sigma^2)/\sigma^2$, tương đương mặt phẳng hyperbolic có độ cong $-1/2$. Nếu $\sigma$ cố định thì chỉ còn một trục phẳng được đổi thang.

**Suy ra cho cặp quan sát được $(C,R)$.** Viết log mật độ chung thành $\log\pi_C+\log p(R\mid C)$. Đạo hàm log mật độ có điều kiện có trung bình bằng 0 trong mỗi loại. Vì vậy hạng chéo triệt tiêu khi lấy kỳ vọng bình phương vi phân, cho

$$
ds^2=\sum_m\frac{d\pi_m^2}{\pi_m}
     +\sum_m\pi_m\frac{d\mu_m^2+2d\sigma_m^2}{\sigma_m^2}.
$$

Điểm đáng chú ý là trọng số $\pi_m$ xuất hiện từ mô hình xác suất. Sự khác nhau bên trong một loại kết quả hiếm đóng góp ít hơn cho metric cục bộ. Phần có điều kiện được co giãn theo trạng thái. Đây là metric cục bộ, không thể cộng các khoảng cách hữu hạn với trọng số của riêng điểm đầu rồi gọi đó là geodesic.

**Ba giới hạn quan trọng.** Công thức trên áp dụng cho dữ liệu có cả mã loại và giá trị liên tục. Nếu loại là nhánh ẩn của Gaussian mixture và chỉ quan sát $R$, Fisher của phân phối biên thường khác. Nếu mã loại được học, cần căn chỉnh ý nghĩa giữa các mẫu và kiểm tra độ ổn định. Cuối cùng, mọi mật độ đều có thể nhúng bằng căn bậc hai lên mặt cầu trong không gian hàm. Lý do để xét tích manifold là hiệu quả biểu diễn ở số chiều hữu hạn. Hình học của họ phân phối chưa chứng minh hình học tối ưu của encoder ảnh.

## 5. Tiêu chí bác bỏ giả thuyết

| Điều cần phân biệt | Đối chứng quyết định |
|---|---|
| Tín hiệu dự đoán mới có ích? | Cùng encoder và predictor phẳng, có và không có quan hệ ở mục 3. Đánh giá dự đoán kết quả trên episode và phép thử chưa dùng để học metric. |
| Việc tách factor có ích? | Một latent phẳng so với nhiều factor phẳng có cùng tổng số chiều, cùng số tham số gần đúng và cùng dữ liệu. |
| Có cần nhiều dấu độ cong? | Giữ K, kích thước, trọng số, loss, bộ mã và phân phối dự đoán. So phẳng, chỉ âm, chỉ dương và học dấu tự do. Kiểm tra nhiều khởi tạo và thang đo. |
| Có học được các vai trò khác nhau? | Bỏ lần lượt từng factor, đo quan hệ nào suy giảm sau khi căn chỉnh hoán vị factor giữa các seed. Nếu mọi quan hệ cùng dựa vào một factor thì chưa có bằng chứng chuyên môn hóa. |

**Ưu tiên cho MixedWM.** Bắt đầu từ mục 3 vì dùng được cho cả kết quả rời rạc. Mục 4 cung cấp một giả thuyết hình học chặt hơn khi có kết quả liên tục và bất định thực sự. Nếu nhiều factor phẳng cũng đạt chất lượng tương đương trên các quan hệ chưa thấy, phần có giá trị nằm ở cách định nghĩa trạng thái dự đoán. Khi đó nên thu hẹp tuyên bố về mixed curvature.
