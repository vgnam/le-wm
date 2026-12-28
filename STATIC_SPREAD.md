# Regularizer tĩnh cho tích các manifold có độ cong khác dấu

**Mục tiêu.** Chỉ dùng phân phối của một tập latent không có thứ tự.
Giữ nguyên hạng prediction của LeWM. Không dùng nhãn, action, thời gian
hay đầu ra predictor để tính regularizer. Có thể dùng riêng regularizer
cho các embedding của ảnh tĩnh. Bảo đảm về prediction ở §4 cần thêm
giả thiết về bài toán dự đoán.

## 1. Hai cách đo độ phân tán

Cho $\mathcal M=\prod_{b=1}^K M_b^{d_b}(\kappa_b)$ là tích các không gian
mẫu Euclidean, cầu hoặc hyperbolic đơn liên với $D=\sum_b d_b$. Chọn
gốc cố định $o$ của encoder. Viết $U=\log_o Z$ theo cơ sở trực chuẩn,
$C=\operatorname{Cov}(U)$. Giả sử moment bậc hai hữu hạn và log ngắn nhất
xác định, tránh đối cực trên cầu. Nếu encoder dùng $\operatorname{Exp}_o$,
lấy vector tiếp tuyến **sau** giới hạn bước, trong miền đơn ánh.

Lấy $Z'$ độc lập cùng luật với $Z$. Đặt $U'=\log_o Z'$ và

$$
\Delta=\frac1D\mathbb E\left[d^2(Z,Z')-\|U-U'\|^2\right]
=\frac{\mathbb E d^2(Z,Z')-2\operatorname{tr} C}{D}.
$$

Đẳng thức cuối đến từ khai triển bình phương và tính độc lập. Dùng phần
phổ từ [phương án covariance trước](INTRINSIC_WORLD_MODEL.md), đặt

$$
H=\frac{C+\delta I}{1+\delta},\qquad
\Psi_\delta(C)=\frac{\operatorname{tr} H-\log\det H-D}{D},\qquad
\boxed{\mathcal R(Z)=\lambda\Psi_\delta(C)+|\Delta|}.
$$

Với $\lambda,\delta>0$, chọn $\delta$ làm ridge. Hệ số của $|\Delta|$
được đặt bằng 1 vì cận ở §4. Dấu tuyệt đối nằm **ngoài** kỳ vọng và tổng
theo các factor, để co và giãn có thể bù nhau. Dạng trace và logdet có tiền
lệ trong [SACReg, Định nghĩa 3.3](https://arxiv.org/pdf/2609.35288#page=5).
Đây là một đề xuất cho dự án, chưa xác lập ưu tiên học thuật.

Cho $Z=E(X)$, $W=E(Y)$, $\widehat W=F(Z,A)$, dùng

$$
\mathcal L=\frac{\mathbb E d^2(\widehat W,W)}D+
                 \tfrac12[\mathcal R(Z)+\mathcal R(W)].
$$

Trong dữ liệu dừng hai regularizer quần thể bằng nhau. Trong dữ liệu ảnh
tĩnh, chỉ lấy $\mathcal R$ và cộng vào loss giữa các view. Không cần bắt
cặp hai thời điểm trong $\mathcal R$. Gốc là một lựa chọn của mô hình.
Xoay cơ sở trực chuẩn không đổi loss, dời gốc có thể thay đổi loss.

## 2. Hạng, collapse và thứ tự mẫu

Trên batch gồm $B$ điểm, dùng covariance với mẫu số $B$ và kỳ vọng trên
$B^2$ cặp có thứ tự, kể cả đường chéo. Đây là công thức đúng cho phân phối
thực nghiệm. Mọi hoán vị batch giữ nguyên cả hai hạng. Trên latent phẳng
$\Delta=0$ chính xác, kể cả khi batch nhỏ.

Gọi $\phi(s)=(s+\delta)/(1+\delta)-1-\log((s+\delta)/(1+\delta))$.
Vì $x-1-\log x\ge0$ và bằng 0 duy nhất tại 1, với $r=\operatorname{rank} C$,

$$
\mathcal R\ge\lambda\frac{D-r}{D}\phi(0),\qquad
\mathcal R=0\iff C=I\ \text{và}\ \Delta=0.
$$

Không cần Gaussian. Ví dụ, phân phối đều trên $\{\pm\sqrt D e_i\}$ trong
không gian phẳng có $\mathcal R=0$. Với $B\le D$, hạng tối đa là $B-1$.
Đây là hạng tuyến tính trong tọa độ log, không phải số bậc tự do phi tuyến.

**Loại nghiệm hằng.** Nếu $X,Y$ cùng luật và lớp mô hình cho phép mã hóa
một hàm vô hướng bị chặn, trung bình 0, phương sai 1 trên một geodesic
qua gốc, thì $\lambda>\delta(1+\delta)$ đủ để loại encoder hằng khỏi
tối ưu toàn cục. Thật vậy, trên đoạn geodesic đủ ngắn, $\Delta=0$.
Chọn phương sai $s$ theo geodesic và dự đoán gốc. So với nghiệm hằng tốt
nhất, hiệu loss nhân $D$ là $s+\lambda[\phi(s)-\phi(0)]$, có đạo hàm
phải tại 0 bằng $1-\lambda/[\delta(1+\delta)]<0$. Điều này không bảo đảm
SGD thoát khỏi mọi điểm dừng hay mô hình giữ lại mọi thông tin.

## 3. Khi nào cả hai dấu xuất hiện?

Ký hiệu $b_j=\mathbb E[d_j^2(Z_j,Z'_j)-\|U_j-U'_j\|^2]$. Với factor
cầu thì $b_j\le0$, với hyperbolic thì $b_j\ge0$, và với phẳng thì $b_j=0$.
Trong tọa độ cực, tỉ số độ dài góc so với phẳng lần lượt là
$|\sin t|/t$ và $\sinh(t)/t$, với $t=\sqrt{|\kappa_j|}r$.
Trên cầu, xét ảnh của đoạn thẳng qua exp. Trên hyperbolic, xét ảnh
của geodesic ngắn nhất qua log. Bất đẳng thức nghiêm khi cặp log không
thẳng hàng. Khi covariance trong từng block có hạng ít nhất hai, sự kiện
đó có xác suất dương.

Vì $D\Delta=\sum_j b_j$, nếu $\Delta=0$ và ít nhất một $b_j\ne0$, phải
có cả hai dấu curvature. Cụ thể, với $d_j\ge2$ và $\mathcal R=0$, hoặc
tất cả factor phẳng, hoặc có cả hai dấu. Không ấn định số block mỗi dấu
và không yêu cầu tổng curvature bằng 0. Mức bù phụ thuộc vào dữ liệu.

**Khi loss chưa bằng 0.** Đặt $B_+=D^{-1}\sum_j\max(b_j,0)$ là tổng mức
giãn, $B_-=D^{-1}\sum_j\max(-b_j,0)$ là tổng mức co và $S=B_++B_-$.
Do $\Delta=B_+-B_-$ ta có

$$
\min(B_+,B_-)=\frac{S-|\Delta|}{2}.
$$

Nếu $S\ge s_0>\varepsilon$ và $|\Delta|\le\varepsilon$, mỗi phía có
đóng góp ít nhất $(s_0-\varepsilon)/2$. Kết luận đúng cả trên batch nếu
tính đủ mọi cặp. Cần theo dõi cả $S$ vì riêng regularizer vẫn cho phép
nghiệm phẳng hoàn hảo với $S=0$. Câu hỏi tiếp theo là khi kết hợp với
prediction, mixed có thể thắng cả hai lớp chỉ dùng một dấu hay không.

## 4. Cận cho hai lớp chỉ dùng một dấu

Giả sử $X,Y$ cùng luật, $T=(X,A)$, và $Y_1,Y_2$ là hai lần lấy mẫu
độc lập có điều kiện theo cùng $T$. Gọi $Q$ là luật chung của chúng sau
khi lấy trung bình theo $T$, và $J$ là tích hai luật biên của $Y$.
Giả sử $Q\le2J$ theo nghĩa độ đo. Đây chỉ là điều kiện đủ dùng trong
chứng minh, không cần hai mẫu cùng trạng thái lúc tính regularizer.
Điều kiện có thể sai với dynamics gần tất định trên không gian liên tục.

Gọi $P_0=D^{-1}\mathbb E\,\operatorname{tr}\operatorname{Cov}(U_Y\mid T)$
với $U_Y=\log_o E(Y)$. Đây là sai số Bayes phẳng khi thấy đầy đủ $T$.

**Tất cả curvature không dương.** Log tại gốc không tăng khoảng cách.
Suy ra $P\ge P_0$, kể cả nếu predictor được thấy đầy đủ $T$.

**Tất cả curvature không âm.** Đặt
$a(y,y')=\|U_y-U_{y'}\|^2-d^2(E(y),E(y'))\ge0$.
Tại điểm dự đoán $p=\widehat W(T)$, lấy các log ngắn nhất của hai đích.
Exp tại $p$ không tăng khoảng cách. Phương sai của hai bản sao độc lập
trong tiếp tuyến cho

$$
\tfrac12\mathbb E[d^2(E(Y_1),E(Y_2))\mid T]
\le \operatorname{tr}\operatorname{Cov}(\log_p W\mid T)
\le \mathbb E[d^2(p,W)\mid T].
$$

Do đó

$$
P_0-P\le\frac{\mathbb E_Q a}{2D}
       \le\frac{\mathbb E_J a}{D}=|\Delta|.
$$

Cả hai lớp đều có $\mathcal L\ge P_0+\lambda\Psi_\delta(C)$. Để áp dụng
[cận phổ phẳng](INTRINSIC_WORLD_MODEL.md) cho vế phải, dùng biến đã
tâm hóa $U_Y-\mathbb E U_Y$. Trừ hằng số giữ nguyên cả covariance và
phương sai có điều kiện, nên không cần gốc là trung bình Fréchet.
Khi encoder phẳng biểu diễn được các hướng tối ưu
và predictor thực hiện được kỳ vọng có điều kiện, hai lớp chứa phẳng đều
đạt cùng infimum với lớp phẳng.

## 5. Một phản ví dụ cho giả thuyết rằng một dấu luôn đủ

Lấy $D=4,K=2$ hoặc $D=64,K=8$, $N=D+1$. Cho $X,A$ độc lập đều trên
$\mathbb Z_N$, $\theta_i=2\pi i/N$, $p=0.4$ và

$$
\Pr(Y=j\mid X=i,A=a)=\frac{1+2p\cos(\theta_j-\theta_{i+a})}{N}.
$$

Ở đây $Y$ đều. Trực giao Fourier cho $Q(j,l)/J(j,l)=
1+2p^2\cos(\theta_j-\theta_l)\le1.32<2$. Hai mode sin, cos đầu tiên có
hệ số dự đoán bình phương $p^2$, mọi mode không hằng khác có hệ số 0.
Theo [phép dựng trước, §6](INTRINSIC_WORLD_MODEL.md), nghiệm phẳng tối ưu
gồm các cặp $\sqrt{2s}\,(\cos(l\theta_i),\sin(l\theta_i))$, $l=1,\dots,D/2$,
với $s=\lambda/(c+\lambda/(1+\delta))-\delta$ và $c=1-p^2$ cho cặp đầu,
$c=1$ cho các cặp sau. Chọn $\lambda=0.025,\delta=0.001$, cả hai phương
sai dương. Predictor xuất cặp đầu quay theo action và nhân $p$, phần còn
lại bằng 0. Cặp đầu xác định trạng thái, nên predictor đủ thông tin.

Chia liên tiếp thành $K$ block. Đưa các vector mã và dự đoán qua exp.
Chọn curvature dương đủ nhỏ cho block đầu, âm cho block thứ hai, còn lại
phẳng. Tọa độ log tại gốc, covariance và $\Psi$ được giữ nguyên.
Block đầu giảm nghiêm ngặt prediction error vì có những cặp dự đoán và
đích không thẳng hàng. Các block còn lại dự đoán tại gốc nên không đổi
sai số. Với một curvature âm cố định đủ nhỏ, $b_2>0$. Chọn curvature
dương nhỏ đến mức $0<-b_1<b_2$, rồi thay đổi curvature âm liên tục về
0. Theo định lý giá trị trung gian có một giá trị âm cho $b_1+b_2=0$.
Vì vậy mixed thắng nghiêm ngặt cả hai lớp một dấu ở cùng số chiều.

Phép dựng cho phép điều chỉnh độc lập hai curvature quanh 0. Nó chưa
chứng minh lợi thế cho tham số hóa buộc $\sum_j\kappa_j=0$. Đây là
so sánh giữa các lớp hàm đủ rộng và không bảo đảm kết quả tối ưu SGD.
Block âm trong ví dụ bù độ phân tán, không tự giảm prediction error.
Lợi thế phụ thuộc vào loss đã chọn và các khoảng cách nội tại. Không
suy ra ưu thế vật lý hoặc hiệu quả trên tập dữ liệu cụ thể.

### Kiểm chứng và giới hạn thực nghiệm

[Script số](theory/check_static_spread.py) dùng mpmath với 60 chữ số thập
phân. Cố định $\kappa_1=0.03$ rồi giải phương trình cân bằng độ phân tán.

| $D,K$ | $\kappa_2$ | Tối ưu của mỗi lớp một dấu | Một nghiệm mixed |
|---|---:|---:|---:|
| 4, 2 | −0.0427101100 | 0.089822143875 | 0.089821520974 |
| 64, 8 | −0.0329904570 | 0.091736084012 | 0.091735849204 |

[StaticSpread.lean](lean/MixedWM/StaticSpread.lean) kiểm tra phần phạt
mất hạng, lập luận hai dấu cho các số hạng có tổng 0 và bước so sánh
hữu hạn khi đã có bất đẳng thức phương sai cặp và điều kiện mật độ.
[SoftSpectrum.lean](lean/MixedWM/SoftSpectrum.lean) kiểm tra phần phổ phẳng
trong mô hình nhiễu cũ. Phần hình học, liên hệ phân phối và phép dựng
Fourier chưa được hình thức hóa đầy đủ.

Kỳ vọng của trị tuyệt đối trên batch khác trị tuyệt đối của kỳ vọng.
Nhiễu ước lượng có thể lớn hơn chênh lệch lý thuyết, đặc biệt khi hai
factor bù nhau. Nên đo riêng $\Psi$, $\Delta$ có dấu từng block và MSE
dự đoán trên tập giữ lại. Tính mọi cặp tốn $O(B^2D)$, có thể chia khối.
Lấy mẫu ngẫu nhiên cặp chỉ bất biến hoán vị theo phân phối lấy mẫu.
