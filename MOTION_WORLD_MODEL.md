# World model với regularizer đo chuyển động latent

**Đề xuất.** Giữ nguyên MSE dự đoán bước tiếp theo. Thay regularizer áp
lên phân phối vị trí bằng phần thưởng cho các hướng dịch chuyển có thể
dự đoán với sai số nhỏ. Chỉ cần bộ ba $(X,A,Y)=(x_t,a_t,x_{t+1})$.
Không cần nhãn trạng thái hay phân phối Gaussian đích.

Động cơ là [Định lý 5 của phương án trước](INTRINSIC_WORLD_MODEL.md#7-giới-hạn-cấu-trúc-của-loss-khi-tự-chọn-dấu-curvature).
Khi log tại tâm Fréchet biến một factor hyperbolic thành Euclidean, phổ
covariance vị trí trong tiếp tuyến được bảo toàn và prediction loss không
tăng. Khoảng cách giữa hai thời điểm có thể co lại. Đề xuất này tính đến
chính sự thay đổi đó. Dạng trace và log-determinant kế thừa ý tưởng của
[SACReg, Định nghĩa 3.3](https://arxiv.org/pdf/2609.35288#page=5).
Chưa có kết luận về tính mới so với toàn bộ tài liệu.

## 1. Mục tiêu

Trên $\mathcal M=\prod_{k=1}^K M_k^{d_k}(\kappa_k)$, $D=\sum_k d_k$, chọn
một gốc cố định $o$ trong hệ tọa độ của encoder. Đặt
$Z=E(X)$, $W=E(Y)$, $\widehat W=F(Z,A)$. Giả sử moment bậc hai hữu hạn
và có geodesic ngắn nhất duy nhất cho các log và phép vận chuyển dùng
dưới đây. Trên cầu cần tránh cặp điểm đối cực.

$$
P=\frac{\mathbb E\,d^2(\widehat W,W)}{D},\qquad
V=\frac{\mathbb E[d^2(o,Z)+d^2(o,W)]}{2D}.
$$

Lấy vector dịch chuyển thực giữa hai code quan sát và vận chuyển song song
về cùng không gian tiếp tuyến. Tính **moment bậc hai không trừ trung bình**.

$$
v=\operatorname{PT}_{Z\to o}\log_Z W,\qquad
G=\mathbb E[vv^\top],\qquad
M=\frac{\operatorname{tr}G}{D}=\frac{\mathbb E\,d^2(Z,W)}{D}.
$$

Đẳng thức cuối đúng vì vận chuyển song song bảo toàn chuẩn. Gồm cả tương
quan giữa các factor. Với $0<\lambda<1/2$, dùng

$$
\boxed{\mathcal L=P+\lambda\left[
V-\frac1D\log\det\left(I+\frac{G}{4\lambda}\right)\right].}
$$

Chỉ $P$ phụ thuộc đầu ra predictor. Trong không gian phẳng $v=W-Z$ và
$P$ là MSE. Khi dịch chuyển cùng một hướng lặp đi lặp lại, phần thưởng
biên cho hướng đó giảm. Hệ số 4 xuất phát từ cận tam giác ở §2.
Gốc là một lựa chọn mô hình, không cần ước lượng tâm Fréchet. Xoay cơ sở
trực chuẩn tại gốc không đổi loss. Thay gốc có thể đổi loss.

## 2. Khi nào mô hình dự đoán có ích?

**Mệnh đề A.** Trên từng batch và cả ở mức kỳ vọng,

$$
\mathcal L\ge P+\lambda V-M/4.
$$

Thật vậy, $\log(1+x)\le x$ cho từng trị riêng đã chia $4\lambda$.
Suy ra $\mathcal L<0$ chứng nhận $P<M/4$. Mốc $M$ chính là sai số của
predictor sao chép $Z$. Encoder hằng tại gốc với dự đoán hoàn hảo có loss
0. Mọi encoder hằng đều có loss không âm.

Nếu $Z,W$ cùng phân phối, với mọi $c$ cố định,

$$
DM\le 2\mathbb E d^2(Z,c)+2\mathbb E d^2(W,c)
=4\mathbb E d^2(W,c).
$$

Do đó $\mathcal L<0$ còn chứng nhận thắng mọi predictor hằng. Đối với
batch, kết luận này cần điều kiện moment tương ứng trên chính batch đó.
Một batch ngẫu nhiên từ chuỗi dừng không mặc nhiên thỏa điều kiện.

**Cận dưới hữu hạn.** Dùng $M\le4V$ và tính lõm của log,

$$
\mathcal L\ge P+\lambda[V-\log(1+V/\lambda)].
$$

Vế phải tiến tới vô cực khi $V$ tăng vô hạn. Phóng to toàn bộ latent
không thể giảm loss tùy ý. Log-determinant có ridge nên không bảo đảm
mọi chiều đều hoạt động.

## 3. Nối với Định lý 7 trong Lean

[Whitening.lean](lean/MixedWM/Whitening.lean) có phép tách
`loss_decomposition` cho prediction có action. Với mô hình phẳng của
định lý đó, giả sử biên hiện tại và tương lai cùng là $\mu$, mỗi tọa độ
là $h_j$ và toán tử nhiễu là $P_N$. Nhân loss với $D$ cho cận

$$
D\mathcal L\ge\sum_j[(1+\lambda)\|h_j\|_2^2-\|P_N h_j\|_2^2]
-\lambda\log\det(I+G/(4\lambda)).
$$

Đặt gốc bằng 0. Không cần whitening cứng hay spectral gap cho bước này.
Để hiểu cận, xét một đặc trưng chuẩn hóa $f$ trong mô hình phẳng dừng.
Đặt $\rho=\mathbb E[f(X)f(Y)]$, $q=\|\mathbb E[f(Y)\mid X,A]\|_2^2$,
$\mathbb E f=0$ và $\mathbb E f^2=1$. Mã hóa bằng $\sqrt s\,f$. Nếu predictor
thực hiện được conditional mean và đây là một hướng tách rời trong $G$,
đóng góp vào $D\mathcal L$ là

$$
\ell(s)=(1-q+\lambda)s-\lambda\log(1+(1-\rho)s/(2\lambda)).
$$

Lấy đạo hàm cho $s\ge0$. Với $\rho<1$,

$$
s^*=\max\left(0,\frac{\lambda}{1-q+\lambda}
                   -\frac{2\lambda}{1-\rho}\right),\qquad
s^*>0\iff q>\frac{1+\rho}{2}+\lambda .
$$

Nếu $\rho=1$ thì $s^*=0$. Trong mô hình một hướng này, đặc trưng hoàn
toàn tĩnh và nhiễu độc lập đều không được ưu tiên. Một hướng dự đoán hoàn
hảo có $q=1$ vẫn cần $1-\rho>2\lambda$. Đây cũng là rủi ro bỏ qua chuyển
động chậm. Không suy rộng công thức tối ưu từng hướng sang trường hợp
không chéo hóa đồng thời, hay khi thay đổi $s$ làm mất thông tin đầu vào
cần thiết cho predictor. Ở $s=0$ đích của riêng hướng này là hằng 0.

## 4. Ví dụ mà curvature âm đem lại lợi thế nghiêm ngặt

**Mệnh đề B.** Với quá trình hữu hạn dưới đây, một cấu hình balanced có
loss thấp hơn mọi mô hình cùng chiều chỉ gồm các factor $\kappa_k\ge0$,
kể cả khi cho phép encoder và predictor tùy ý. Điều này liên quan đến
loss tổng. Cả hai lớp đều có thể đạt $P=0$.

### Quá trình có action

Xét $K$ chẵn, các block có cùng chiều $d\ge2$. Mỗi block trạng thái
lấy đều một trong $2d$ nhãn $(j,\sigma)$, với $j=1,\ldots,d$ và
$\sigma\in\{-1,1\}$. Các block độc lập. Action ngẫu nhiên theo block
quyết định hoàn toàn nhãn tiếp theo.

- Ở nửa số block loại H, action là một hoán vị có dấu lấy đều, tác động
  lên nhãn. Khi bỏ action, nhãn sau độc lập với nhãn trước.
- Ở các block loại S, action giữ hoặc lật dấu với xác suất bằng nhau,
  còn $j$ giữ nguyên.

Gọi $U$ là tập các chỉ số $j$ của loại S. Khi bỏ action và điều kiện theo
$U$, hai trạng thái $X,Y$ độc lập cùng luật. Vì vậy mọi predictor bỏ qua
action đều có $M\le4P$: điều kiện theo $U$, lấy hai đích độc lập cùng
luật với $Y$, độc lập với dự đoán, rồi dùng bất đẳng thức tam giác qua
dự đoán. Từ §2, loss âm ở đây đòi hỏi sử dụng action. Kết luận này không
đúng cho mọi môi trường.

### Cận cho tất cả geometry không âm

Trong tích Euclidean và cầu, $\operatorname{Exp}_o$ không tăng khoảng
cách. Mỗi factor cầu có hệ số vi phân theo bán kính bằng 1 và theo
phương góc có trị tuyệt đối $|\sin(\sqrt\kappa r)/(\sqrt\kappa r)|\le1$.
Áp dụng cho đoạn thẳng giữa hai log tại gốc. Với $u=\log_o Z$ và
$w=\log_o W$, ta được

$$
DM\le \mathbb E\|u-w\|^2
=2DV-2\mathbb E\|\mathbb E[u\mid U]\|^2\le 2DV .
$$

Dùng Jensen cho log và $P\ge0$,

$$
\mathcal L\ge\lambda[V-\log(1+V/(2\lambda))]
\ge\lambda[1-2\lambda-\log(1/(2\lambda))].
$$

Cận đạt ở mô hình phẳng. Chọn $s=1-2\lambda$, $r=\sqrt{ds}$, mã hóa
nhãn bằng $r\sigma e_j$, và dự đoán đúng theo action. Khi đó $V=s$ và
$G=2sI$. Mọi block có phương sai dương.

### Nghiệm mixed

Giữ các vector tiếp tuyến trên, lấy $\operatorname{Exp}_o$ theo từng
block. Đặt curvature $-k$ cho H và $+k$ cho S, với $k>0$ đủ nhỏ để
$2r\sqrt k<\pi$. Giữ dự đoán chính xác. Vẫn có $P=0$, $V=s$.
Loại S chỉ di chuyển trên cùng đường kính nên moment vẫn là $2sI$.
Loại H có ba loại cặp điểm gồm trùng, đối hướng và vuông góc. Độ dài
ứng với cặp vuông góc thỏa

$$
l=\frac{\operatorname{arcosh}(\cosh^2(\sqrt k r))}{\sqrt k}>\sqrt2\,r .
$$

Bất đẳng thức theo khai triển $\cosh^2 x=(1+\cosh(2x))/2$. So với
$\cosh(\sqrt2 x)$, hệ số bậc hai bằng nhau và mọi hệ số bậc chẵn từ
bốn trở lên đều lớn hơn. Bất biến qua mọi hoán vị có dấu tại gốc và
tính tương thích của vận chuyển song song với đẳng cự cho moment H
bằng $g_H I$. Vector trung bình bằng 0 nên các khối chéo triệt tiêu.
Tính theo xác suất $1/(2d)$ đối hướng và $(d-1)/d$ vuông góc,

$$
g_H=\frac{2r^2+(d-1)l^2}{d^2}>2s .
$$

Vậy log-determinant tăng nghiêm ngặt trong khi $P,V$ giữ nguyên. Cấu
hình này đạt loss thấp hơn tối ưu của toàn bộ lớp không âm. Có thể thay
S bằng phẳng nếu không có ràng buộc balanced. Ví dụ chứng minh giá trị
của việc cho phép dấu âm, chưa chứng minh cần cả hai dấu.

### Kiểm tra số

[check_motion.py](theory/check_motion.py) liệt kê các cặp trong từng block,
tính vector log đã vận chuyển bằng định luật cosine và kiểm tra moment.
Với $\lambda=0.025$, $k=0.04$,

| $D,K$ | Tối ưu khi mọi $\kappa_b\ge0$ | Nghiệm balanced |
|---|---:|---:|
| 4, 2 | −0.051143306839 | −0.051217532425 |
| 64, 8 | −0.051143306839 | −0.051638559544 |

### Ranh giới kiểm chứng

[Motion.lean](lean/MixedWM/Motion.lean) kiểm tra cận log theo trace,
bất đẳng thức metric cho phân phối hữu hạn, hệ quả thắng hai baseline,
cận vô hướng khi $\operatorname{tr}G\le 2DV$, và bước tách loss phẳng
bằng định lý cũ. Lean dùng tổng trước khi chia $D$, nhận các trị riêng
như đầu vào. Phần log map, vận chuyển, liên hệ giữa phổ và trace, điều
kiện độc lập và ví dụ hình học vẫn là chứng minh trên giấy.

Đây là đề xuất lý thuyết. Cần kiểm tra riêng khả năng giữ lại biến chuyển
động chậm và nguy cơ curvature âm chạm biên chỉ để tăng phần thưởng.
Loss âm trên tập huấn luyện không bảo đảm khả năng tổng quát hóa.
