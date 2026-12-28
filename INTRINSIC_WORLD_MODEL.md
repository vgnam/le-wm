# Học world model trên tích các manifold bằng sai số dự đoán và phổ hiệp phương sai

**Phạm vi.** Mỗi mẫu gồm quan sát hiện tại $X$, action $A$ và quan sát kế
tiếp $Y$. Mục tiêu là học dự đoán latent kế tiếp. Không cần nhãn trạng thái,
decoder, cặp âm hay phân phối đích Gaussian. Ta cho phép hình học latent khác
hình học của quá trình sinh dữ liệu.

**Kết quả chính.** Có thể dùng cùng một hàm vô hướng $h$ để tính ngưỡng loại
predictor hằng và cận dưới cho toàn bộ mô hình phẳng. Có một quá trình hữu hạn
có action mà một biểu diễn mixed curvature đạt loss thấp hơn cận phẳng. Khoảng
cách trong ví dụ rất nhỏ. Cả hai mô hình được chấm bằng sai số nội tại của
chính chúng, nên không suy ra ưu thế về khôi phục trạng thái vật lý. Đặc biệt,
§7 chỉ ra rằng với encoder và predictor đủ linh hoạt, mọi factor âm có thể
được thay bằng factor phẳng mà không làm tăng loss khi được tự chọn dấu.

## 1. Cơ sở từ các bài đã đọc

| Công trình | Kết quả dùng ở đây và giới hạn |
|---|---|
| [Gu và cộng sự, ICLR 2019, §3.1](https://openreview.net/pdf?id=HJxeWnCcF7#page=4) | Học embedding và curvature trên tích các không gian mẫu. Phương trình (2) cần khoảng cách đồ thị. Ta chỉ dùng cấu trúc metric tích. |
| [Skopek, Ganea và Bécigneul, Mixed-curvature VAEs, §3](https://arxiv.org/pdf/1911.08411) | Cho phép thay đổi curvature từng thành phần và lấy giới hạn phẳng. Kết quả cho ELBO không trực tiếp bảo đảm chất lượng dự đoán latent. |
| [Sáez de Ocáriz Borde, GRaM 2026, Thm. 1](https://openreview.net/attachment?id=WGDhHJKyll&name=pdf) | Product metric có ràng buộc với các mặt phẳng hỗn hợp. Không giả định một tích với số chiều cho trước có thể đẳng cự với mọi manifold. |
| [LeJEPA, phần Prediction Loss](https://arxiv.org/pdf/2511.08544#page=12) và [LeWM, Fig. 1, Eq. 3](https://arxiv.org/pdf/2603.19312#page=5) | Giữ cấu trúc hai hạng của LeWM. Predictor nhận code và action, còn regularizer chỉ nhìn các code do encoder sinh ra. |
| [VICReg](https://arxiv.org/abs/2105.04906) và [λ-JEPA, Định nghĩa 3.3](https://arxiv.org/pdf/2609.35288#page=5) | Phương sai, covariance và đặc biệt trace trừ log-determinant đã có tiền lệ. Ở giới hạn phẳng, regularizer bên dưới tương ứng phần covariance của SACReg với hệ số gắn nhau và một hằng số cộng. |
| [LocaLeJEPA](https://arxiv.org/abs/2610.28458) và [mô tả của đồng tác giả](https://alessioborgi.github.io/blog/jepa/localejepa/) | Học phân phối cục bộ theo cụm. Ở đây dùng một tâm nội tại cho mỗi phân phối thời gian và chỉ điều chuẩn moment bậc hai. |
| [Pennec, Ch. 2](https://www.cis.jhu.edu/~tingli/App_of_Lie_group/learning/Pennec_HDR.pdf#page=26), [Balov, Định nghĩa 2](https://arxiv.org/pdf/0807.4690#page=8), [Afsari, Tron và Vidal, Thm. 2.6](https://arxiv.org/pdf/1201.0925#page=5) | Nền tảng cho log map, covariance trong không gian tiếp tuyến và tính duy nhất của tâm Fréchet khi dữ liệu đủ tập trung. |
| [Klindt và cộng sự](https://arxiv.org/pdf/2605.26379), [Cui và cộng sự, Thm. 3.1](https://arxiv.org/pdf/2606.27014#page=4) | Gợi ý phân tích theo phổ của phép lấy kỳ vọng có điều kiện. Bài toán bên dưới cho phép phương sai mềm và predictor phi tuyến. Không dùng kết luận nhận diện latent thật. |
| [Boylan và Hokamp, AC-MTM](https://arxiv.org/pdf/2608.17542) | Một hướng khác giữ forward prediction và thêm inverse dynamics. Ở đây không thêm head. Hệ quả là chống collapse không tự bảo đảm model sử dụng action. |

Các mệnh đề bên dưới được suy ra cho mục tiêu cụ thể này. Chưa xác lập tính
mới so với toàn bộ tài liệu nghiên cứu.

### Phần kế thừa từ các chứng minh Lean trong repo

Số thứ tự của các định lý cũ thuộc bản MixedWM ban đầu. [Danh sách các
kết quả chính](lean/MixedWM.lean) cũng kiểm tra các tiên đề được sử dụng.

| Kết quả cũ | Liên hệ với loss này |
|---|---|
| [Định lý 2](lean/MixedWM/GaussianTarget.lean), [các hằng số](lean/MixedWM/Cost.lean) | Có cận dưới cho sai số đọc affine các factor có bán kính cố định từ code có luật Gaussian chính xác. Đây là động cơ để nới điều kiện phân phối. Kết quả không tự áp dụng cho SIGReg hữu hạn hay predictor phi tuyến. |
| [Định lý 3 và 7](lean/MixedWM/Whitening.lean) | Định lý 3 dùng alignment. Định lý 7 xét đúng bài toán dự đoán có action. Kế thừa phép tách loss của định lý 7, cho phép các chiều có phương sai khác nhau. |
| [Định lý 4](lean/MixedWM/ReadShape.lean) | Nhận diện đường tròn trong mô hình tích các mặt cầu bán kính cố định với phần phẳng. Không suy ra dấu curvature của các factor tùy ý. |
| [Mệnh đề 5](lean/MixedWM/Slices.lean) | Một số phân phối cùng bán kính không phân biệt được sau khi gộp các lát chiếu. Phép gộp khác với lấy trung bình thống kê kiểm định riêng từng hướng. |
| [Mệnh đề 6](lean/MixedWM/Retraction.lean) | Sai số bậc nhất sau chiếu lên tiếp tuyến mặt cầu, với nhiễu đẳng hướng. Không phải cận cho geodesic MSE hữu hạn. |

**Lưu ý ký hiệu.** Trong hàm Lean `gap_of_threshold`, $\kappa$ là tốc độ
trộn nhiễu theo factor. Điều kiện $\kappa_{\max}<2\kappa_{\min}$ ở đó
không phải ràng buộc lên các độ cong có dấu $\kappa_b$ trong tài liệu này.

## 2. Định nghĩa loss

Cho $\mathcal M=\prod_{b=1}^K M_b^{d_b}(\kappa_b)$ với metric tích chuẩn,
$D=\sum_b d_b$. Mỗi factor là không gian mẫu đơn liên đầy đủ có độ cong
hằng, với chiều ít nhất hai. Cho phép thêm trục Euclidean một chiều.
Đặt $Z=E(X)$, $W=E(Y)$ và $\widehat W=F(Z,A)$. Giữ nguyên hạng dự đoán

$$
P=\frac1D\mathbb E\,d_{\mathcal M}^2(\widehat W,W)
=\frac1D\sum_b\mathbb E\,d_{\kappa_b}^2(\widehat W_b,W_b).
$$

Nếu mọi $\kappa_b=0$, $P$ đúng bằng MSE trên từng tọa độ. Không chia $P$
cho một baseline, không đổi nhãn huấn luyện. Với $U$ là $Z$ hoặc $W$, đặt

$$
\mu_U=\arg\min_m \mathbb E\,d^2(m,U),\qquad
u=\log_{\mu_U}U,\qquad C_U=\mathbb E[uu^\top].
$$

Giả sử có moment bậc hai hữu hạn, tâm duy nhất, log ngắn nhất xác định hầu
chắc chắn và được phép lấy đạo hàm dưới kỳ vọng tại tâm. Với phân phối hữu
hạn, một điều kiện đủ đơn giản cho mỗi factor cầu là hỗ trợ nằm trong một
quả cầu mở bán kính nhỏ hơn $\pi/(4\sqrt{\kappa_b})$. Tâm được tính riêng
từng factor vì tổng bình phương khoảng cách tách được. Nối các log trong
cơ sở trực chuẩn rồi mới lấy **một covariance đầy đủ**, bao gồm tương quan
giữa các factor.

Với $\delta>0$ và $\lambda>0$, đặt

$$
\phi_\delta(s)=\frac{s+\delta}{1+\delta}-1-
                  \log\frac{s+\delta}{1+\delta},\qquad
\Psi(C)=\frac1D\sum_{j=1}^D\phi_\delta(s_j(C)),
$$

với $s_j$ là các trị riêng. Tương đương, $\Psi(C)=(\mathrm{tr}\,M-
\log\det M-D)/D$ với $M=(C+\delta I)/(1+\delta)$. Mục tiêu cuối cùng là

$$
\boxed{\mathcal L=P+\frac{\lambda}{2}\big[\Psi(C_Z)+\Psi(C_W)\big].}
$$

Đơn vị phương sai tham chiếu được chọn là 1. Đây là một lựa chọn về
thang đo. Ví dụ phân phối rời rạc đều trên $\{\pm\sqrt D\,e_j\}$ trong
không gian phẳng cũng có $\Psi=0$.

### Vì sao phải chọn tâm cẩn thận?

Điều kiện bậc nhất của trung bình Fréchet cho $\mathbb E u=0$. Vì
$\|u\|=d(\mu_U,U)$, ta có đồng nhất thức quan trọng

$$
\boxed{\mathrm{tr}\,C_U/D=\inf_{m\in\mathcal M}\mathbb E\,d^2(m,U)/D.} \tag{1}
$$

Phép đẳng cự biến đổi tâm tương ứng và tác động trực giao lên các log.
Do đó phổ, trace và loss khi biến đổi đồng thời cả dự đoán và đích đều
bất biến. Một gốc chọn tùy ý rồi trừ trung bình tọa độ log có thể làm sai (1).

**Phản ví dụ.** Trên cầu đơn vị, lấy ba điểm đồng xác suất, cùng cách cực
bắc $\pi/4$ và cách nhau $120^\circ$ về kinh độ. Đối xứng và tính duy nhất
cho tâm là cực bắc. Sai số hằng tối thiểu trước khi chia $D$ là
$\pi^2/16\simeq0.61685$. Tại một điểm mẫu, hai log khác 0 có độ dài
$l=\arccos(1/4)$ và cosine của góc xen giữa bằng $1/5$ theo định luật cosine
trên cầu. Sau khi trừ trung bình ba log, trace bằng
$2l^2/3-(2+2/5)l^2/9=2l^2/5\simeq0.69497$. Vì vậy dùng điểm mẫu ngẫu
nhiên làm gốc không giữ được ngưỡng dự đoán dưới đây.

## 3. Chống collapse ở mức hàm mục tiêu

**Mệnh đề 1.** $\Psi\ge0$, bằng 0 khi và chỉ khi $C=I$. Nếu
$\mathrm{rank}(C)=r$ thì

$$
\Psi(C)\ge \frac{D-r}{D}\phi_\delta(0),\qquad
\phi_\delta(0)=\log\frac{1+\delta}{\delta}-\frac1{1+\delta}.
$$

Thật vậy, $x-1-\log x\ge0$ và mỗi hướng mất hạng đóng góp đúng
$\phi_\delta(0)$. Mạnh hơn, tỉ lệ trị riêng $\le\tau$ bị chặn trên bởi
$\Psi(C)/\phi_\delta(\tau)$ với $0\le\tau<1$, do $\phi_\delta$ giảm trên
$[0,1]$. Đây là hạng tuyến tính của covariance log. Nó không đo được mọi
dạng dư thừa phi tuyến.

**Định lý 1.** Giả sử $X,Y$ cùng phân phối, tồn tại đặc trưng vô hướng
bị chặn $f$ có trung bình 0, phương sai 1, và lớp mô hình thực hiện được
phép dựng dưới đây. Nếu

$$
\lambda>\delta(1+\delta),
$$

thì encoder hằng không thể là nghiệm tối ưu toàn cục, với mọi vector
curvature khả thi, kể cả trường hợp balanced.

**Chứng minh.** Encoder hằng có loss ít nhất $\lambda\phi_\delta(0)$.
Trên một geodesic đơn vị $\gamma$ nằm trong miền lồi chuẩn, chọn
$E_s(x)=\gamma(\sqrt{s}f(x))$ với $s>0$ nhỏ, và dự đoán $\gamma(0)$.
Tâm là $\gamma(0)$, covariance có phổ $(s,0,\ldots,0)$ và $P=s/D$.
Hiệu so với collapse nhân $D$ là

$$
s+\lambda[\phi_\delta(s)-\phi_\delta(0)].
$$

Đạo hàm phải tại 0 bằng $1-\lambda/[\delta(1+\delta)]<0$. Vậy tồn tại
một mã khác hằng tốt hơn. Nếu predictor có thể dự đoán
$m=\mathbb E[f(Y)\mid f(X),A]$ trên chính geodesic đó, thay $s$ ở hạng
đầu bằng $(1-\mathbb E m^2)s$. Như vậy hướng dễ dự đoán có ngưỡng thấp hơn.

**Bản minibatch.** Với $B$ cặp độc lập cùng luật, mẫu số covariance là
$B$, kỳ vọng phương sai mẫu của $f$ bằng $(B-1)/B$. Cùng phép lấy đạo hàm
cho điều kiện đủ $\lambda>\delta(1+\delta) B/(B-1)$ trên loss minibatch
kỳ vọng. Không cần $X$ và $Y$ độc lập trong cùng một cặp. Nếu $B\le D$,
covariance tại tâm có hạng tối đa $B-1$, nên không thể đạt $\Psi=0$.
Không có kết luận rằng SGD thoát khỏi mọi điểm dừng suy biến.

## 4. Một ngưỡng để phân biệt dự đoán với co nhỏ latent

Với $c\ge0$ và $w>0$, định nghĩa

$$
h_w(c)=\min_{s\ge0}\{cs+w\phi_\delta(s)\},\qquad
s_w(c)=\max\left(0,\frac{w}{c+w/(1+\delta)}-\delta\right).
$$

Đạo hàm bằng $c+w/(1+\delta)-w/(s+\delta)$ và đạo hàm bậc hai dương.
Vì vậy $s_w$ là nghiệm duy nhất và

$$
h_w(c)=
\begin{cases}
w\log(1+(1+\delta)c/w)-\delta c,& c<w/[\delta(1+\delta)],\\
w\phi_\delta(0),& c\ge w/[\delta(1+\delta)].
\end{cases} \tag{2}
$$

**Định lý 2.** Đặt $V=\mathrm{tr}(C_W)/D$, là MSE của predictor hằng tốt
nhất theo (1). Nếu $V>0$ thì

$$
\mathcal L\ge h_w(P/V),\qquad
w=\begin{cases}
\lambda,& Z,W\text{ cùng luật},\\
\lambda/2,&\text{trường hợp tổng quát}.
\end{cases}
$$

**Chứng minh.** Tính lồi cho $\Psi(C_W)\ge\phi_\delta(V)$. Nếu hai luật
giống nhau, hai regularizer trùng nhau. Nếu không, bỏ hạng không âm của
$Z$. Do đó $\mathcal L\ge(P/V)V+w\phi_\delta(V)\ge h_w(P/V)$.
Hàm $h_w$ không giảm vì là infimum của các hàm affine có hệ số góc không âm.
Nếu $V=0$ thì bản thân regularizer đã cho $\mathcal L\ge w\phi_\delta(0)$.

**Hệ quả.** $\mathcal L<h_w(1)$ chứng nhận $P<V$. Với
$\delta=0.001,\lambda=0.025$, các ngưỡng là $0.09186368$ khi hai phân
phối latent trùng nhau và $0.05394295$ trong trường hợp tổng quát.
Đây là ví dụ số, chưa chọn siêu tham
số theo thực nghiệm. Điều kiện đủ này có thể lỏng. Khi có $V$ chính xác,
hãy so sánh trực tiếp $P$ với $V$. Trên một batch riêng, dùng $w=\lambda/2$
trừ khi hai phân phối thực nghiệm thật sự trùng nhau. Không áp dụng ngưỡng
này cho loss SIGReg, loss tương đối, hoặc một trung bình tọa độ xấp xỉ.

## 5. Cận phổ cho prediction có action

Giả sử phân phối dừng, $\mathcal H=L_0^2(Y)$ là không gian các hàm vô hướng
trung bình 0 và $\dim\mathcal H\ge D$. Đặt

$$
Tf=\mathbb E[f(Y)\mid X,A],\qquad
1\ge\alpha_1\ge\alpha_2\ge\cdots\ge0
$$

với $\alpha_j$ là các trị riêng của $T^*T$ trên $\mathcal H$. Giả sử không
gian hữu hạn chiều hoặc toán tử compact với cơ sở riêng, bổ sung các trị
riêng 0 khi cần. Với $\|f\|_2=1$, $\|Tf\|_2^2$ là phần phương sai giải
thích được khi quan sát đầy đủ $X,A$. Việc predictor chỉ thấy $E(X),A$
có thể làm tăng sai số.

**Định lý 3.** Nếu mọi factor là Euclidean hoặc hyperbolic đơn liên thì

$$
\boxed{\mathcal L\ \ge\ \frac1D\sum_{j=1}^D h_\lambda(1-\alpha_j).} \tag{3}
$$

Trong trường hợp phẳng, cận đạt được nếu lớp encoder thực hiện được các
đặc trưng dưới đây và conditional mean của chúng tính được từ code hiện
tại và action.

**Chứng minh.**

1. Đặt $U=\log_{\mu_W}W$, $\widehat U=\log_{\mu_W}\widehat W$. Ở độ cong
   không dương, $\|\widehat U-U\|\le d(\widehat W,W)$. Thật vậy, trong
   tọa độ cực của mỗi factor, metric có dạng
   $dr^2+S_\kappa(r)^2d\omega^2$ với $S_0(r)=r$ và
   $S_\kappa(r)=\sinh(\sqrt{-\kappa}r)/\sqrt{-\kappa}\ge r$ khi $\kappa<0$.
   Log không tăng độ dài đường cong. Cộng bình phương qua các factor.
2. Chéo hóa $C_W$ và viết các tọa độ $U_j=\sqrt{s_j}f_j(Y)$ với
   $s_1\ge\cdots\ge s_D$ và $f_j$ trực chuẩn. Hướng có phương sai 0 được
   bổ sung tùy ý. Do kỳ vọng có điều kiện tối ưu cho MSE,

   $$
   DP\ge\mathbb E\|U-\widehat U\|^2
   \ge\sum_j s_j(1-\|Tf_j\|^2).
   $$

3. Với mọi $l\le D$, tổng $\sum_{j\le l}\|Tf_j\|^2\le\sum_{j\le l}\alpha_j$.
   Thật vậy, khai triển theo cơ sở riêng của $T^*T$, hệ số của mỗi
   $\alpha_i$ là bình phương độ dài hình chiếu vector riêng lên không
   gian sinh bởi $f_1,\ldots,f_l$. Các hệ số thuộc $[0,1]$ và tổng bằng
   $l$. Nhân các bất đẳng thức với $s_l-s_{l+1}\ge0$, đặt $s_{D+1}=0$
   và cộng lại, được $DP\ge\sum_j(1-\alpha_j)s_j$.
4. Cộng $\lambda\sum_j\phi_\delta(s_j)$ rồi áp dụng (2) theo từng tọa độ.
   Trong không gian phẳng lấy $f_j$ là vector riêng, đặt
   $E_j(x)=\sqrt{s_\lambda(1-\alpha_j)}f_j(x)$ và dự đoán conditional
   mean chính xác. Phương sai tối ưu tăng theo khả năng dự đoán.

**Phạm vi.** Nếu phẳng đạt cận, một product chỉ gồm các factor không dương
không thể hạ mục tiêu quần thể dưới nghiệm đó theo các giả thiết trên.
Giới hạn kiến trúc, sai số tối ưu hóa hoặc batch hữu hạn có thể thay đổi
so sánh thực nghiệm.

### Phạm vi đã kiểm tra bằng Lean của (3)

[SoftSpectrum.lean](lean/MixedWM/SoftSpectrum.lean) nhập trực tiếp
[Whitening.lean](lean/MixedWM/Whitening.lean) và qua đó dùng
[Spectral.lean](lean/MixedWM/Spectral.lean). Trong mô hình nhiễu cũ,
trạng thái trước nhiễu là $\varphi(X,A)$ có luật $\mu$. Kernel bảo toàn
$\mu$ có toán tử trung bình $P_N$ với cơ sở riêng Hilbert và các hệ số
$\ell_i\ge0$. Đây là giả thiết của `NoiseModel`. Khi đó
$Tf=(P_N f)\circ\varphi$, nên $\|Tf\|^2=\|P_N f\|^2$ và các hệ số phổ
trong (3) là $\alpha_j=\ell_{i_j}^2$ trên các hướng không hằng được chọn.

Viết code trong cơ sở riêng của covariance là $u_j=a_j h_j$, với họ
$h$ có trung bình 0, covariance đúng bằng $I$, và $a_j^2=s_j$ giảm dần.
Đây là giả thiết về cách biểu diễn code trong định lý Lean, không phải
thao tác whitening áp đặt lên đầu ra mạng. $F_j$ là predictor tùy ý có
sai số khả tích. Khi đó `soft_prediction_lower_bound` cho

$$
\sum_j h_w(1-\ell_{i_j}^2)
\le \mathrm{predLoss}(u,F)+w\sum_j\phi_\delta(a_j^2).
$$

Lean dùng tổng trước khi chia $D$. Chứng minh gồm bốn bước.

1. `mode_prefix` áp dụng `ky_fan` và `NoiseModel.hasSum_norm_P` cho từng
   nhóm $k$ hướng đầu. Các hệ số phổ có thể bằng nhau.
2. `weighted_of_prefix` dùng phép cộng từng phần với các trọng số $a_j^2$.
3. `loss_decomposition` cũ áp dụng trực tiếp lên từng $a_jh_j$.
4. `spectralFloor_le` chặn dưới cả hai nhánh của (2) bằng bất đẳng thức
   log. Định lý tổng hợp không yêu cầu predictor đạt tối ưu.

Phần đã hình thức hóa là cận cho các tọa độ vô hướng với mô hình nhiễu
cũ. Việc dựng cơ sở từ covariance bất kỳ, liên hệ hình học giữa log và
khoảng cách, điều kiện đạt cận, các kết quả về tâm Fréchet và ví dụ hình
học ở §§6–7 vẫn là chứng minh toán học trên giấy.

**Phiên bản mixed.** Nếu trong mỗi factor dương, mọi đường geodesic ngắn
nhất được dùng từ dự đoán tới đích nằm trong quả cầu quanh tâm bán kính
$r_b<\pi/\sqrt{\kappa_b}$, đặt

$$
L=\max\left(\{1\}\cup
\left\{\frac{\sqrt{\kappa_b}r_b}{\sin(\sqrt{\kappa_b}r_b)}:\kappa_b>0\right\}\right).
$$

Ở đây $S_\kappa(r)=\sin(\sqrt\kappa r)/\sqrt\kappa$ cho factor dương.
So sánh phần xuyên tâm và phần góc cho $\|\widehat U-U\|\le Ld(\widehat W,W)$.
Vì vậy (3) vẫn đúng nếu thay $1-\alpha_j$ bằng $(1-\alpha_j)/L^2$.
Cận suy yếu gần điểm đối cực. Một cận dưới thấp hơn tự nó chưa chứng
minh mixed tốt hơn, nên cần ví dụ đạt bất đẳng thức nghiêm.

## 6. Ví dụ có action cho lợi thế nghiêm ngặt

**Định lý 4.** Có một quá trình dừng hữu hạn mà cả Free và Balanced
đều cho phép loss thấp hơn infimum của mọi mô hình Euclidean cùng chiều.
Ví dụ đúng cho cả $D=4,K=2$ và $D=64,K=8$. Không đặt trước manifold
thật của dữ liệu.

**Dữ liệu.** Cho $N=D+1$, $X,A$ độc lập đều trên $\mathbb Z_N$,
$\theta_i=2\pi i/N$, và $p=0.4$. Lấy xác suất

$$
\Pr(Y=j\mid X=i,A=a)
=\frac{1+2p\cos(\theta_j-\theta_{i+a})}{N}.
$$

Các xác suất dương và tổng 1. Lấy trung bình theo action cho $Y$ đều,
độc lập $X$. Nếu bỏ action thì mọi dự đoán độc lập với đích, nên có
$P\ge V$ và $\mathcal L\ge h_\lambda(1)$ với mọi geometry.

**Tối ưu phẳng.** Vì $N$ lẻ, các cặp
$f_l(i)=\sqrt2(\cos(l\theta_i),\sin(l\theta_i))$, $1\le l\le D/2$,
tạo cơ sở trực chuẩn trên hàm trung bình 0 (theo từng tọa độ vô hướng).
Tổng các căn bậc $N$ của đơn vị cho $Tf_1=p f_1(X+A)$ và $Tf_l=0$ khi
$l>1$. Do đó chỉ hai trị riêng khác 0 và đều bằng $p^2$.
Với $\delta=10^{-3}$ và $\lambda=0.025$, đặt $s_1=s_\lambda(1-p^2)>0$
và $s_0=s_\lambda(1)>0$. Nối $\sqrt{s_1}f_1$ và các $\sqrt{s_0}f_l$
còn lại thành $u(i)$. Cặp đầu phân biệt mọi trạng thái. Vì vậy predictor
có thể tính $v(i,a)=(p\sqrt{s_1}f_1(i+a),0,\ldots,0)$ từ code và action.
Theo (3), nghiệm phẳng này đạt

$$
L_{\rm flat}^*=\frac{2h_\lambda(1-p^2)+(D-2)h_\lambda(1)}{D}.
$$

**Nghiệm mixed.** Chọn $\kappa=(0.04,-0.04,0,\ldots,0)$ và chia các tọa
độ liên tiếp thành $K$ block bằng nhau. Vector này vừa có tổng bằng 0,
vừa có độ trải $0.08<0.1$, thỏa cả hai cách tham số hóa trong repo.
Mã hóa $\operatorname{Exp}_o u(i)$ và dự đoán $\operatorname{Exp}_o v(i,a)$
trên product. Tất cả log của factor dương nằm trong bán kính
$\pi/(4\sqrt{0.04})$, vì bình phương chuẩn trong block này chỉ bằng
$2s_1+(D/K-2)s_0$. Mỗi vector log có trung bình 0. Tính duy nhất của
tâm trong miền trên cho $\mu=o$, nên covariance và cả regularizer được
giữ **chính xác** như ở nghiệm phẳng.

Ở các block sau, dự đoán là gốc. Khoảng cách tới gốc đúng bằng chuẩn
vector log. Trong block cầu đầu tiên, ảnh qua $\operatorname{Exp}_o$ của
đoạn thẳng nối $v_1$ và $u_1$ có độ dài nhỏ hơn độ dài đoạn thẳng nếu
hai vector không thẳng hàng, do $S_\kappa(r)<r$ ở mọi bán kính dương
đang xét. Khoảng cách geodesic còn nhỏ hơn hoặc bằng độ dài ảnh đó.
Sự kiện không thẳng hàng có xác suất dương. Vì vậy $P_{\rm mixed}<P_{\rm flat}$
với cùng regularizer, suy ra

$$
\inf_{\rm Free}\mathcal L\le\inf_{\rm Balanced}\mathcal L
\le\mathcal L_{\rm mixed\ witness}<L_{\rm flat}^*.
$$

Ở đây lớp mô hình được phép thực hiện các ánh xạ trên tập hữu hạn.
Với predictor residual, vận tốc cần thiết là log tại code hiện tại của
điểm dự đoán, tồn tại trong miền xét. Không khẳng định một MLP cụ thể
sẽ tối ưu tới nghiệm đó.

### Kiểm tra số độc lập

[Chương trình kiểm tra](theory/check_intrinsic.py) tính trực tiếp bằng
định luật cosine trên cầu và hyperbolic, dùng 60 chữ số thập phân. Chạy
bằng Python có gói mpmath. Không cần GPU, dữ liệu hay checkpoint.

| $D,K$ | Tối ưu phẳng | Nghiệm mixed đã dựng | Chênh lệch |
|---|---:|---:|---:|
| 4, 2 | 0.089822143875 | 0.089821313314 | $8.306\cdot10^{-7}$ |
| 64, 8 | 0.091736084012 | 0.091735770899 | $3.131\cdot10^{-7}$ |

Trong chứng minh, block âm có phương sai dương nhưng dự đoán ở tâm.
Chênh lệch đến từ co khoảng cách phương góc trên cầu. Thay block âm
bằng phẳng giữ nguyên loss nếu bỏ ràng buộc balanced. Do đó ví dụ chưa
chứng minh cần cả hai dấu. Để kiểm tra một trường hợp cả hai block đều có
tín hiệu dự đoán, chương trình cũng cộng $2q\cos(l(\theta_j-\theta_{i+a}))$
vào tử của xác suất, với $q=0.08$ và $l=1+D/(2K)$. Phổ có thêm hai trị
riêng $q^2$. Ở 64 chiều chênh lệch tính được là $3.028\cdot10^{-7}$.

## 7. Giới hạn cấu trúc của loss khi tự chọn dấu curvature

**Định lý 5.** Giả sử $Z$ và $W$ cùng luật. Giả sử lớp mô hình cho phép
đổi tọa độ của encoder và liên hợp predictor như dưới đây. Từ bất kỳ
nghiệm mixed nào của bài toán Free, thay mọi factor hyperbolic bằng
Euclidean cùng chiều có thể giữ nguyên regularizer và không làm tăng
prediction loss. Do đó

$$
\boxed{\inf_{\kappa\ \mathrm{Free},E,F}\mathcal L
=\inf_{\kappa_b\ge0,\ E,F}\mathcal L}
$$

với cùng cận trên curvature. Kết quả này không cần giả thiết compact của §5.

**Chứng minh.** Với factor âm, đặt $G_b=\log_{\mu_b}$ trong một cơ sở trực
chuẩn cố định tại tâm của phân phối mã. Đó là song ánh toàn cục từ không
gian hyperbolic đơn liên sang $\mathbb R^{d_b}$. Trên factor còn lại đặt
$G_b=\mathrm{Id}$. Lấy $G=\prod_b G_b$ và

$$
E'=G\circ E,\qquad F'(z',a)=G\big(F(G^{-1}z',a)\big).
$$

Tâm mới của factor đã thay là 0 vì $\mathbb E\log_{\mu_b} Z_b=0$.
Trong cả hai thời điểm, log tại tâm của mã mới chính bằng log cũ trong cơ
sở đã chọn. Mọi tương quan chéo được giữ nguyên. Theo bước 1 của §5,
$G_b$ không tăng khoảng cách trên từng factor bị thay, nên
$d(G\widehat W,GW)\le d(\widehat W,W)$ cho từng mẫu. Chiều ngược lại
của đẳng thức infimum do lớp không âm là lớp con của Free.

**Hệ quả cho thiết kế nghiên cứu.** Không thể dùng riêng mục tiêu này để
khẳng định mô hình cần factor âm khi lớp hàm không bị giới hạn. Balanced
có thể buộc xuất hiện dấu âm bằng ràng buộc tổng bằng 0. Việc đó không
chứng tỏ thành phần âm hữu ích. Định lý không áp dụng trực tiếp cho MLP
cố định nếu phép liên hợp vượt ngân sách kiến trúc, cho hai phân phối có
tâm khác nhau, hoặc cho kỳ vọng của loss dùng tâm ước lượng lại trên mỗi
minibatch. Nếu mục tiêu là chứng minh lợi ích riêng của độ cong âm, cần
nêu một giới hạn thật của predictor và so sánh với lớp chỉ gồm các factor
không âm ở cùng ngân sách. Đối chứng chỉ có flat là chưa đủ.

## 8. Các giới hạn cần giữ khi chuyển từ lý thuyết sang thực nghiệm

- **Dự đoán hằng và bỏ qua action là hai lỗi khác nhau.** Nếu một đặc trưng
  bất biến theo thời gian được sao chép hoàn hảo, loss có thể thấp mà model
  vẫn bỏ qua action. Ví dụ ở §6 cố ý loại đường tắt này.
- **Độ cong làm thay đổi thước đo.** Ví dụ trên chứng minh bất đẳng thức
  cho chính mục tiêu nội tại. Đánh giá dynamics nên dùng thêm cùng một
  đại lượng quan sát ở các mô hình, so sánh với sao chép trạng thái, và
  kiểm tra độ nhạy khi tráo action.
- **Tâm gần đúng.** Cần kiểm tra điều kiện miền cầu, độ lớn trung bình log
  và sai số tối ưu của tâm. Chỉ đạo hàm nhỏ chưa chứng nhận tâm toàn cục.
  Nếu đã biết $0\le\widetilde V-V\le\epsilon$, thì $P<\widetilde V-\epsilon$
  vẫn chứng nhận thắng predictor hằng. Không dùng tùy tiện ngưỡng §4 với
  covariance ước lượng tại một điểm mẫu.
- **Quần thể và batch.** Kỳ vọng của log-determinant mẫu khác log-determinant
  tổng thể. Định lý 3 và 4 là kết quả quần thể. Các đường cong train hoặc
  validation hữu hạn không tự động thỏa cùng cận.
