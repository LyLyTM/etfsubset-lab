# etfsubset-lab — Subset closure của simplex ETF trong neural collapse

Lab kiểm chứng bằng số học chính xác (`Fraction`, thư viện chuẩn Python
thuần, không numpy) tính chất: lấy bất kỳ tập con lớp nào của một simplex
ETF rồi recenter (trừ trung bình của tập con), hình học thu được vẫn là
simplex ETF của số lớp còn lại — và đo xem một metric kiểu
"equiangularity error" nhìn thấy gì, mù ở đâu, nhạy ở đâu.

## Nguồn và phạm vi — đọc kỹ trước khi dùng

- Lab này chỉ dựa trên **abstract** của arXiv:2612.36393 (Weidong Zheng,
  Fen Lian, Kongyang Chen, Dongfu Yin, nộp 22/12/2026), theo các ý được
  nêu trong abstract: recentered class means của mọi tập con lớp tạo
  simplex ETF; cosine đã center của các lớp giữ lại trùng nhau giữa model
  gốc và model retrain dưới neural collapse (NC) lý tưởng; global
  centering gây nhiễu zero-sum cùng tỉ số inner product/tích chuẩn dạng
  đóng; lớp lạ ép mean inner product với lớp huấn luyện âm theo
  translation energy; retained-class equiangularity error đo độ lệch
  khỏi hình học lý tưởng.
- Lab **không** khẳng định tái lập chứng minh, CCFR hay bất kỳ công thức
  toàn văn nào của tác giả. Toàn văn không được đọc khi làm lab này.
- Mọi mô hình phụ trong lab — định nghĩa equiangularity error, nhiễu tọa
  độ hữu tỉ, nội suy suppression, mô hình lớp lạ `u = -K·c`, mô phỏng
  feature NC, classifier alignment — đều do **lab tự định nghĩa tường
  minh** trong docstring của `etfsubset/core.py`, không phải định nghĩa
  hay công thức của tác giả. Khi một kết quả thuộc mô hình của lab,
  README và docstring đều ghi rõ điều đó.

## Hình học nền (dạng đóng, chính xác)

Simplex ETF `K` lớp (`K ≥ 2`): class mean đã center `v_i` có
`||v_i|| = 1`, `<v_i, v_j> = -1/(K-1)` với `i ≠ j`. Gram
`G_K = (K/(K-1))·I - (1/(K-1))·J`, giá trị riêng `0` (vector `1`, bội 1)
và `K/(K-1)` (không gian bù trực giao, bội `K-1`): hạng `K-1`, nửa xác
định dương, tổng mỗi hàng bằng 0. Lab kiểm chứng điều này bằng vector
riêng tường minh (`psd_certificate`), không dùng thư viện số.

Tọa độ đã scale bỏ căn: `w_i = e_i - (1/K)·1 ∈ R^K` (Fraction), với
`v_i = sqrt(K/(K-1))·w_i` và `Gram(w) = ((K-1)/K)·G_K`; cosine không đổi
nên mọi phép tính trên `w` là hữu tỉ chính xác.

Subset `S`, `k = |S|`, `2 ≤ k ≤ K`. Gram con chưa recenter vẫn có cosine
`-1/(K-1)` (dấu vết global centering của model `K` lớp). Sau recentering
`H·G_S·H` với `H = I - (1/k)·J`, vì `G_S = (K/(K-1))·I - (1/(K-1))·J` và
`H·J·H = 0` nên `H·G_S·H = (K/(K-1))·H`, suy ra dạng đóng:

- `norm2` recentered: `K(k-1)/((K-1)k)` — bằng nhau ở mọi lớp giữ lại;
- offdiag recentered: `-K/((K-1)k)`;
- cosine recentered: `offdiag/norm2 = -1/(k-1)` đúng bằng `Fraction`,
  chỉ phụ thuộc `k`, không phụ thuộc `K` hay tập con cụ thể. Đây là
  subset closure ở mức cosine: model gốc (chỉ lấy subset + recenter) và
  model retrain ETF `k` lớp có cùng cosine đã center dưới NC lý tưởng.
- Hiệu cosine: `-1/(k-1) - (-1/(K-1)) = -(K-k)/((k-1)(K-1))`;
  tỉ số inner recentered/gốc `= K/k`.
- Zero-sum: `||sum_S||² = k(K-k)/(K-1)`, `||mean_S||² = (K-k)/(k(K-1))`,
  `<sum_S, sum_phần_bù> = -k(K-k)/(K-1)`, tỉ số
  `inner/(||sum_S||·||sum_phần_bù||) = -1` khi `k < K`
  (tức `sum_S = -sum_phần_bù`); `k = K` thì tổng bằng 0, tỉ số không
  xác định.
- Khoảng cách bình phương cặp lớp: gốc `2K/(K-1)`; recentered chưa
  chuẩn hóa cũng `2K/(K-1)` (recentering là phép tịnh tiến chung);
  recentered đã chuẩn hóa `2k/(k-1)`.

Equiangularity error (định nghĩa của lab): với ma trận cosine `k×k`,
mục tiêu `-1/(k-1)` ngoài đường chéo;
`max_error = max_{i<j} |cos_ij + 1/(k-1)|`,
`rms_error` là căn trung bình bình phương độ lệch trên các cặp `i<j`.
ETF đúng cho error đúng 0. Khi norm bằng nhau và Gram hữu tỉ, cosine và
`max_error`/`rms_squared` là `Fraction` chính xác; `cosine_squared_signed`
cho `sign(cos)·cos²` chính xác kể cả khi norm khác nhau.

## Cấu trúc repo (9 file)

```
README.md
LICENSE                  (MIT, copyright Ly Ly)
.gitignore
etfsubset/__init__.py    (rỗng)
etfsubset/core.py        (toàn bộ logic, docstring đầy đủ)
tests/__init__.py        (rỗng)
tests/test_etfsubset.py  (38 test unittest, có oracle độc lập)
benchmarks/__init__.py   (rỗng)
benchmarks/bench.py      (8 bảng, seed cố định)
```

API chính của `etfsubset.core`: `gram_etf`, `etf_eigenvalues`,
`psd_certificate`, `subset_gram`, `recentered_gram`, `cosine_matrix`
(`exact=True` khi norm bằng nhau), `cosine_squared_signed`,
`recentered_norm2/offdiag/cosine`, `census`, `census_upto`,
`global_centering_report`, `equiangularity_error`,
`scaled_etf_coordinates`, `perturb_coordinates`,
`perturbed_subset_error`, `suppression_translation_cosine/error`,
`noisy_gram_interpolation_errors`, `norm_heterogeneity_error`,
`unknown_class_mean_inner`, `unknown_class_coordinate_check`,
`simulate_nc`, `classifier_alignment`, `subset_classifier_gaps`.

## Cách chạy

```bash
python3 -m unittest discover -s tests -v   # 38 test
python3 benchmarks/bench.py                # 8 bảng
```

Chỉ cần Python 3 chuẩn (đã chạy trên Python 3.12). Không cài thêm gói.

## Kết quả benchmark thật

Số liệu dưới đây lấy nguyên từ output của `python3 benchmarks/bench.py`
(seed cố định trong code). Bảng 1–3, 5, 6 là `Fraction` chính xác;
bảng 4, 7, 8 có float do nhiễu/mô phỏng seed cố định.

### Bảng 1 — Census subset closure, K = 2..12

Mọi tập con có từ 2 lớp trở lên đều được kiểm chứng trực tiếp bằng
`H·G_S·H`: tổng **8100 tập con** (K=12: 4083), max lệch cosine so với
`-1/(k-1)` bằng **0** ở mọi K, norm bằng nhau ở mọi lớp giữ lại.

### Bảng 2 — Global centering và zero-sum, K = 10

Cosine gốc luôn `-1/9`; cosine recentered đi từ `-1` (k=2) qua
`-1/2, -1/3, -1/4, -1/5, -1/6, -1/7, -1/8` tới `-1/9` (k=10). Hiệu
cosine từ `-8/9` (k=2) thu hẹp dần về `0` (k=10); `||mean_S||²` từ
`4/9` (k=2) về `0`. Khoảng cách bình phương cặp lớp giữ nguyên `20/9`
trước/sau recentering chưa chuẩn hóa ở mọi k. Classifier gap (K=10,
k=4): gốc `10/9`, recenter chưa chuẩn hóa `10/9`, recenter đã chuẩn hóa
`4/3`.

### Bảng 3 — Điểm mù của equiangularity error (K = 10, k = 4)

| Trường hợp | max error |
|---|---|
| Retrain thật: ETF 4 lớp | 0 |
| Suppression: subset K=10 + recenter | 0 |
| Suppression từ K=7 khác, cùng k=4 | 0 |
| Norm lệch nhau (scale 1, 2, 1/3, 5) | 5.551e-17 (float; `cos²` có dấu exact = -1/9) |

Metric chỉ thấy cosine Gram: mù với K gốc, tập lớp đã bỏ, scale từng
lớp, phép xoay/tịnh tiến sau recentering. Riêng nó không phân biệt được
retrain thật với suppression đã recenter dưới NC lý tưởng.

### Bảng 4 — Độ nhạy với nhiễu tọa độ hữu tỉ (K = 10, k = 5, seed 42)

| eps | max error | RMS error |
|---|---|---|
| 0 | 0.000000 | 0.000000 |
| 1/100 | 0.013319 | 0.007459 |
| 1/20 | 0.064232 | 0.036063 |
| 1/10 | 0.121649 | 0.068488 |
| 1/5 | 0.212886 | 0.120622 |
| 2/5 | 0.309069 | 0.179798 |

Nội suy Gram `G(t) = (1-t)·G_nhiễu(eps=1/10, seed 3) + t·G_ETF_5`:
max error đi `0.160817 → 0.120613 → 0.080409 → 0.040204 → 0` tại
`t = 0, 1/4, 1/2, 3/4, 1` — giảm tuyến tính đúng theo `(1-t)`. Metric
nhạy với phần nhiễu hướng còn lại.

### Bảng 5 — Centering chưa đầy đủ (K = 12, k = 5, Fraction)

Mô hình lab: `x_i(t) = v_i - t·mean_S`. Cosine đi từ `-1/11` (t=0,
error `7/44 ≈ 0.1591`) qua `-47/328` (t=1/5), `-79/421` (t=2/5),
`-68/307` (t=3/5), `-293/1207` (t=4/5, error `35/4828 ≈ 0.0072`) tới
`-1/4` (t=1, error 0). Metric bắt được centering chưa xong, và error
giảm đơn điệu theo t (test kiểm chứng trên lưới 0..1 bước 1/10).

### Bảng 6 — Lớp lạ, mô hình lab (K = 10, Fraction)

Mô hình lab tự định nghĩa (không phải công thức của tác giả): lớp huấn
luyện `m_i = v_i + c`, `E = ||c||²` là translation energy theo định
nghĩa của lab, lớp lạ `u = -K·c` để zero-sum toàn bộ. Mean inner
product `(1/K)·sum_i <m_i, u> = -K·E`: với `E = 0, 1/10, 2/5, 5/2, 10`
cho mean inner `0, -1, -4, -25, -100`, khớp kiểm chứng tọa độ trực tiếp
(`c = gamma·1`, `E = K·gamma²`). Âm khi `E > 0`, tuyến tính theo `E`.
Từng cặp `<m_i, u> = -K·<v_i, c> - K·E` chỉ bằng nhau mọi i khi c trực
giao mọi `v_i`.

### Bảng 7 — Mô phỏng feature NC (K = 10, n = 100/lớp, seed 2026)

Mô hình lab: `x = v_y + sigma·N(0, I_K)`; within/between là định nghĩa
NC1-style của lab (xem docstring `simulate_nc`), accuracy là
nearest-class-mean trên tập test độc lập 200 mẫu/lớp.

| sigma | within | between | within/between | NCM acc | equi max err |
|---|---|---|---|---|---|
| 0.00 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0.000000 |
| 0.05 | 0.0244 | 0.9987 | 0.0245 | 1.0000 | 0.014267 |
| 0.10 | 0.0977 | 0.9978 | 0.0979 | 1.0000 | 0.028614 |
| 0.20 | 0.3908 | 0.9975 | 0.3918 | 0.9995 | 0.057471 |
| 0.30 | 0.8793 | 0.9990 | 0.8802 | 0.9545 | 0.086423 |
| 0.50 | 2.4425 | 1.0076 | 2.4241 | 0.6950 | 0.144019 |

### Bảng 8 — Subset empirical (K = 10 giữ k = 5, sigma = 0.3, seed 99)

| n/lớp | NCM acc (k=5) | equi max err | equi RMS err | within/between |
|---|---|---|---|---|
| 5 | 0.9700 | 0.180720 | 0.107212 | 0.6260 |
| 20 | 0.9750 | 0.083673 | 0.063447 | 0.7876 |
| 50 | 0.9770 | 0.122043 | 0.086276 | 0.8603 |
| 100 | 0.9760 | 0.094351 | 0.043895 | 0.9023 |
| 400 | 0.9790 | 0.031365 | 0.015746 | 0.8943 |
| 1000 | 0.9770 | 0.017353 | 0.008475 | 0.8931 |

Empirical mean tiến về ETF khi n tăng (error cuối bảng nhỏ hơn đầu
bảng khoảng 10 lần), nhưng không đơn điệu từng bước theo một seed cố
định (n=50 cao hơn n=20): nhiễu trung bình hóa giảm theo xu hướng
`~sigma/sqrt(n)`, không giảm chắc chắn ở từng n riêng lẻ. Accuracy lớp
giữ lại ổn định quanh 0.97–0.98 trong khi equiangularity error thay đổi
hơn một bậc độ lớn: hai đại lượng đo hai thứ khác nhau.

## Phát hiện đáng kể

1. **Subset closure là đẳng thức chính xác, không phải xấp xỉ**: 8100
   tập con (K tới 12) đều cho cosine recentered đúng `-1/(k-1)` bằng
   `Fraction`, norm bằng nhau. Hệ quả trực tiếp: cosine đã center của
   lớp giữ lại không chứa thông tin nào về K gốc hay về việc model có
   được retrain hay không, dưới NC lý tưởng.
2. **Equiangularity error mù có cấu trúc**: error = 0 đồng thời cho
   retrain thật, suppression từ bất kỳ K nào (miễn cùng k), và cả khi
   norm từng lớp bị scale lệch nhau tùy ý. Muốn phân biệt các trường
   hợp này phải đo thêm thứ metric không thấy (norm, K gốc, lịch sử
   huấn luyện), chứ không thể chỉ dựa vào cosine Gram.
3. **Metric nhạy đúng chỗ còn lại**: nhiễu hướng (bảng 4, error tăng
   theo eps, giảm tuyến tính theo phần nhiễu còn lại khi nội suy) và
   centering chưa đầy đủ (bảng 5, error giảm đơn điệu về 0 khi t → 1).
4. **Recentering không đổi khoảng cách cặp lớp** (chưa chuẩn hóa) và
   không đổi classifier logit gap (`K/(K-1)`); chỉ khi chuẩn hóa lại
   unit-norm gap mới thành `k/(k-1)`. Nhiều "cải thiện hình học" sau
   khi bỏ lớp là hệ quả của phép chuẩn hóa, không phải của recentering.
5. **Zero-sum ép dấu âm trong mô hình lớp lạ của lab**: mean inner
   product bằng đúng `-K·E`, nên chỉ cần translation energy dương là
   âm, và độ lớn tỉ lệ tuyến tính với E (bảng 6). Đây là hệ quả của mô
   hình lab đặt ra, không phải kiểm chứng công thức của tác giả.
6. **Empirical equiangularity error bị chi phối bởi nhiễu lấy mẫu**
   (`sigma`, `n`) chứ không chỉ bởi hình học thật (bảng 7–8): so sánh
   error giữa hai model mà không cố định sigma/n/seed là so sánh nhiễu.

## Kiểm chứng

- 38 test unittest, gồm oracle độc lập: recentered Gram tính bằng tọa
  độ trực tiếp đối chiếu `H·G·H`; census nhỏ brute force; nhân ma trận
  thủ công kiểm chứng vector riêng; zero-sum tính thẳng từ Gram mở
  rộng; suppression cosine đối chiếu tọa độ; lớp lạ đối chiếu tọa độ
  Fraction; ca biên `k=2` (cosine -1), `k=K` (recentering là đồng nhất
  trên Gram), `K=2`.
- Test chạy khoảng 8 giây (phần lớn là census K tới 12 bằng Fraction);
  benchmark 8 bảng chạy khoảng 9 giây. Cả hai đều seed cố định, kết quả
  tái lập được.

## Giới hạn

- Chỉ abstract của arXiv:2612.36393 được dùng làm điểm khởi hành; lab
  không kiểm chứng toàn văn, chứng minh, CCFR, hay bất kỳ khẳng định
  thực nghiệm nào của tác giả trên model thật.
- NC lý tưởng (class mean đúng ETF, feature sụp về mean) là giả thiết
  của mô hình; model thật chỉ tiệm cận, và bảng 7–8 cho thấy nhiễu lấy
  mẫu một mình đã tạo equiangularity error đáng kể.
- Mô phỏng feature dùng nhiễu Gaussian đẳng hướng trong `R^K` và
  nearest-class-mean: đủ để đo xu hướng, không mô phỏng kiến trúc,
  optimizer hay dữ liệu thật nào.
- Mô hình lớp lạ giả thiết zero-sum toàn bộ và tịnh tiến chung `c`;
  lớp lạ thật không nhất thiết thỏa hai điều này.
- Census dừng ở K=12 vì liệt kê mọi tập con tăng theo `2^K`; dạng đóng
  trong code đúng cho mọi K ≥ 2 nhưng chỉ được liệt kê kiểm chứng tới
  K=12.

## English summary

Exact-arithmetic lab (pure Python standard library, `Fraction`, no
numpy) on simplex-ETF subset closure in neural collapse, based only on
the abstract of arXiv:2612.36393. Recentering any subset of an ETF
yields an ETF of the retained size: cosine exactly `-1/(k-1)`,
verified over all 8100 subsets for K up to 12. The lab defines its own
equiangularity error and shows where it is blind (genuine retrain vs
suppression from any original K, per-class norm scaling) and where it
is sensitive (directional noise, incomplete centering), plus closed
forms for global-centering/zero-sum effects, a lab-defined
unknown-class translation-energy model (mean inner product `-K·E`),
seeded NC feature simulation, and classifier-gap analysis. It does not
reproduce the authors' proofs, CCFR, or full-text formulas.

## Giấy phép

MIT — xem `LICENSE`.
