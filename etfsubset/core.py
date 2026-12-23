"""Subset closure cua simplex ETF trong neural collapse (lab tu dinh nghia).

Pham vi va nguon
----------------
Lab nay chi dua tren *abstract* cua arXiv:2612.36393 (Weidong Zheng,
Fen Lian, Kongyang Chen, Dongfu Yin, nop 22/12/2026) nhu duoc tom tat
trong de bai cua lab: recentered class means cua moi tap con lop tao
simplex ETF; cosine centered cua lop giu lai trung nhau giua model goc
va model retrain duoi neural collapse (NC) ly tuong; global centering
gay nhieu zero-sum; lop la ep mean inner product voi lop huan luyen am
theo translation energy; retained-class equiangularity error do lech
hinh hoc ly tuong.

Lab KHONG tai lap chung minh, CCFR hay bat ky cong thuc toan van nao cua
tac gia. Moi mo hinh phu (equiangularity error, nhieu, noi suy, lop la,
mo phong feature NC, classifier alignment) deu do lab tu dinh nghia
tuong minh trong docstring/README, khong phai dinh nghia cua tac gia.

Quy uoc hinh hoc
----------------
Simplex ETF K lop (K >= 2): cac class mean da center v_i co
||v_i|| = 1 va <v_i, v_j> = -1/(K-1) voi i != j. Gram G_K co duong cheo
1, ngoai duong cheo -1/(K-1). G_K = (K/(K-1)) I - (1/(K-1)) J nen gia
tri rieng la 0 (vector 1, boi 1) va K/(K-1) (khong gian bu truc giao,
boi K-1); hang K-1, nua xac dinh duong, tong moi hang bang 0.

Toa do da scale (bo can): w_i = e_i - (1/K) 1 trong R^K (Fraction).
Khi do v_i = sqrt(K/(K-1)) w_i, Gram(w) = ((K-1)/K) G_K, cosine
khong doi. Moi phep tinh tren w la huu ti chinh xac.

Chi dung thu vien chuan Python; khong numpy. Fraction duoc dung o moi
noi ket qua la huu ti; float chi xuat hien khi co can bac hai (RMS,
renormalize sau nhieu, mo phong Gaussian) va duoc ghi ro.
"""

from fractions import Fraction
from itertools import combinations
import math
import random

__all__ = [
    "gram_etf",
    "etf_eigenvalues",
    "psd_certificate",
    "centering_matrix",
    "subset_gram",
    "recentered_gram",
    "cosine_matrix",
    "cosine_squared_signed",
    "recentered_norm2",
    "recentered_offdiag",
    "recentered_cosine",
    "census",
    "census_upto",
    "subset_sum_norm2",
    "subset_mean_norm2",
    "subset_sum_inner_complement",
    "subset_sum_cosine_ratio",
    "global_centering_report",
    "equiangularity_error",
    "equiangularity_error_from_cosines",
    "scaled_etf_coordinates",
    "gram_from_coordinates",
    "recenter_coordinates",
    "perturb_coordinates",
    "perturbed_subset_error",
    "suppression_translation_cosine",
    "suppression_translation_error",
    "noisy_gram_interpolation_errors",
    "norm_heterogeneity_error",
    "unknown_class_mean_inner",
    "unknown_class_coordinate_check",
    "simulate_nc",
    "classifier_alignment",
    "subset_classifier_gaps",
]


# ----------------------------------------------------------------------
# Kiem tra dau vao
# ----------------------------------------------------------------------

def _check_K(K):
    if not isinstance(K, int) or isinstance(K, bool) or K < 2:
        raise ValueError("K phai la so nguyen >= 2")
    return K


def _check_k(K, k):
    _check_K(K)
    if not isinstance(k, int) or isinstance(k, bool) or not 2 <= k <= K:
        raise ValueError("k phai la so nguyen voi 2 <= k <= K")
    return k


def _check_square(G, name="G"):
    n = len(G)
    if n < 2:
        raise ValueError("%s phai co kich thuoc >= 2" % name)
    for row in G:
        if len(row) != n:
            raise ValueError("%s phai la ma tran vuong" % name)
    return n


def _as_fraction(x, name):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x)
    raise ValueError("%s phai la Fraction hoac int" % name)


# ----------------------------------------------------------------------
# Gram ETF, gia tri rieng, chung chi PSD
# ----------------------------------------------------------------------

def gram_etf(K):
    """Gram unit-norm cua simplex ETF K lop, Fraction chinh xac.

    G[i][i] = 1, G[i][j] = -1/(K-1) (i != j).
    """
    _check_K(K)
    off = Fraction(-1, K - 1)
    return [[Fraction(1) if i == j else off for j in range(K)]
            for i in range(K)]


def etf_eigenvalues(K):
    """Gia tri rieng dang dong cua gram_etf(K).

    Tra ve tuple ((gia_tri, boi), ...): (0, 1) va (K/(K-1), K-1).
    Suy tu G = (K/(K-1)) I - (1/(K-1)) J: J co gia tri rieng K tren
    span{1} va 0 tren phan bu truc giao.
    """
    _check_K(K)
    return ((Fraction(0), 1), (Fraction(K, K - 1), K - 1))


def _mat_vec(G, x):
    return [sum(G[i][j] * x[j] for j in range(len(x)))
            for i in range(len(G))]


def psd_certificate(K):
    """Kiem chung PSD/hang cua gram_etf(K) bang vector rieng tuong minh.

    Kiem tra chinh xac bang Fraction:
    - G @ 1 = 0 (tong moi hang = 0), nen 0 la gia tri rieng;
    - G @ (e_i - e_{K-1}) = (K/(K-1)) (e_i - e_{K-1}) cho i < K-1:
      K-1 vector doc lap tuyen tinh trong khong gian rieng duong;
    - do do hang = K-1 va G nua xac dinh duong (hai gia tri rieng
      dang dong o etf_eigenvalues deu >= 0).
    """
    _check_K(K)
    G = gram_etf(K)
    lam = Fraction(K, K - 1)
    ones = [Fraction(1)] * K
    row_sums_zero = all(v == 0 for v in _mat_vec(G, ones))
    basis_ok = True
    for i in range(K - 1):
        x = [Fraction(0)] * K
        x[i] = Fraction(1)
        x[K - 1] = Fraction(-1)
        if _mat_vec(G, x) != [lam * v for v in x]:
            basis_ok = False
    return {
        "K": K,
        "eigenvalues": etf_eigenvalues(K),
        "rank": K - 1,
        "row_sums_zero": row_sums_zero,
        "ones_in_kernel": row_sums_zero,
        "complement_basis_ok": basis_ok,
        "psd": row_sums_zero and basis_ok and lam > 0,
    }


# ----------------------------------------------------------------------
# Tap con, recentering, cosine
# ----------------------------------------------------------------------

def centering_matrix(k):
    """H = I - (1/k) J, Fraction chinh xac."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 2:
        raise ValueError("k phai la so nguyen >= 2")
    return [[(Fraction(1) if i == j else Fraction(0)) - Fraction(1, k)
             for j in range(k)] for i in range(k)]


def subset_gram(K, S):
    """Gram con cua ETF K lop tren tap chi so S (khong recenter).

    Duong cheo van 1, ngoai duong cheo van -1/(K-1): day la hinh hoc
    'global centering' cua model goc khi chi giu lai cac lop trong S.
    """
    _check_K(K)
    S = tuple(S)
    if len(S) < 2:
        raise ValueError("tap con phai co it nhat 2 lop")
    if len(set(S)) != len(S):
        raise ValueError("tap con khong duoc trung chi so")
    for i in S:
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < K:
            raise ValueError("chi so lop ngoai [0, K)")
    G = gram_etf(K)
    return [[G[i][j] for j in S] for i in S]


def _mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(m))
             for j in range(p)] for i in range(n)]


def recentered_gram(G):
    """H G H voi H = I - (1/k) J: Gram cua cac mean da tru trung binh.

    Giu nguyen kieu so: Fraction vao thi Fraction ra.
    """
    k = _check_square(G)
    H = centering_matrix(k)
    return _mat_mul(_mat_mul(H, G), H)


def cosine_matrix(G, exact=False):
    """Ma tran cosine tu Gram G.

    exact=True: chi chap nhan khi moi phan tu duong cheo bang nhau
    (norm bang nhau) va la Fraction/int; khi do cos[i][j] =
    G[i][j]/G[i][i] la Fraction chinh xac (khong can can). Day la
    truong hop cua ETF va cua subset da recenter.
    exact=False: float, cos[i][j] = G[i][j]/sqrt(G[i][i] G[j][j]).
    """
    k = _check_square(G)
    if exact:
        d0 = _as_fraction(G[0][0], "G[0][0]")
        if d0 <= 0:
            raise ValueError("norm2 phai duong")
        for i in range(k):
            if _as_fraction(G[i][i], "G[i][i]") != d0:
                raise ValueError(
                    "cosine exact can norm bang nhau o moi lop")
        return [[_as_fraction(G[i][j], "G[i][j]") / d0
                 for j in range(k)] for i in range(k)]
    out = []
    for i in range(k):
        row = []
        for j in range(k):
            denom = math.sqrt(float(G[i][i]) * float(G[j][j]))
            if denom == 0.0:
                raise ValueError("norm bang 0")
            row.append(float(G[i][j]) / denom)
        out.append(row)
    return out


def cosine_squared_signed(G):
    """sign(cos) * cos^2 tung cap, Fraction chinh xac ke ca khi norm
    khac nhau: sign(G[i][j]) * G[i][j]^2 / (G[i][i] G[j][j])."""
    k = _check_square(G)
    out = []
    for i in range(k):
        row = []
        for j in range(k):
            g = _as_fraction(G[i][j], "G[i][j]")
            di = _as_fraction(G[i][i], "G[i][i]")
            dj = _as_fraction(G[j][j], "G[j][j]")
            if di <= 0 or dj <= 0:
                raise ValueError("norm2 phai duong")
            sign = Fraction(0) if g == 0 else Fraction(1 if g > 0 else -1)
            row.append(sign * g * g / (di * dj))
        out.append(row)
    return out


def recentered_norm2(K, k):
    """||v_i - mean_S||^2 dang dong: K(k-1)/((K-1)k), Fraction.

    Suy tu H G_S H = (K/(K-1)) H vi G_S = (K/(K-1)) I - (1/(K-1)) J
    va H J H = 0, H I H = H.
    """
    _check_k(K, k)
    return Fraction(K * (k - 1), (K - 1) * k)


def recentered_offdiag(K, k):
    """<v_i - mean_S, v_j - mean_S> (i != j): -K/((K-1)k), Fraction."""
    _check_k(K, k)
    return Fraction(-K, (K - 1) * k)


def recentered_cosine(K, k):
    """Cosine sau recentering: offdiag/norm2 = -1/(k-1), Fraction.

    Chi phu thuoc k, khong phu thuoc K hay tap con cu the nao: day la
    subset closure o muc cosine.
    """
    _check_k(K, k)
    return recentered_offdiag(K, k) / recentered_norm2(K, k)


# ----------------------------------------------------------------------
# Census moi tap con
# ----------------------------------------------------------------------

def census(K):
    """Kiem chung subset closure cho MOI tap con S cua K lop, |S| >= 2.

    Voi tung S: tinh H G_S H truc tiep (Fraction), kiem tra moi norm2
    bang recentered_norm2(K, k), moi offdiag bang
    recentered_offdiag(K, k), va cosine exact bang -1/(k-1).
    Tra ve dict: so tap con theo k, tong so, lech cosine lon nhat
    (Fraction, ky vong 0), norm co bang nhau khong, tat ca dat khong.
    """
    _check_K(K)
    by_k = {}
    total = 0
    max_dev = Fraction(0)
    norms_equal = True
    all_ok = True
    for k in range(2, K + 1):
        count = 0
        target = Fraction(-1, k - 1)
        want_norm2 = recentered_norm2(K, k)
        want_off = recentered_offdiag(K, k)
        for S in combinations(range(K), k):
            count += 1
            R = recentered_gram(subset_gram(K, S))
            C = cosine_matrix(R, exact=True)
            for i in range(k):
                if R[i][i] != want_norm2:
                    norms_equal = False
                    all_ok = False
                for j in range(k):
                    if i != j:
                        if R[i][j] != want_off:
                            all_ok = False
                        dev = abs(C[i][j] - target)
                        if dev > max_dev:
                            max_dev = dev
        by_k[k] = count
        total += count
    return {
        "K": K,
        "subsets_by_k": by_k,
        "total_subsets": total,
        "max_cosine_deviation": max_dev,
        "norms_equal": norms_equal,
        "all_ok": all_ok and max_dev == 0,
    }


def census_upto(K_max):
    """census(K) cho K = 2..K_max (lab dung toi 12)."""
    _check_K(K_max)
    return [census(K) for K in range(2, K_max + 1)]


# ----------------------------------------------------------------------
# Global centering / zero-sum (dang dong, Fraction)
# ----------------------------------------------------------------------

def subset_sum_norm2(K, k):
    """||sum_{i in S} v_i||^2 = k(K-k)/(K-1). Bang 0 khi k = K."""
    _check_k(K, k)
    return Fraction(k * (K - k), K - 1)


def subset_mean_norm2(K, k):
    """||mean_S||^2 = (K-k)/(k(K-1))."""
    _check_k(K, k)
    return Fraction(K - k, k * (K - 1))


def subset_sum_inner_complement(K, k):
    """<sum_S, sum_{phan bu}> = k(K-k) * (-1/(K-1))."""
    _check_k(K, k)
    return Fraction(-k * (K - k), K - 1)


def subset_sum_cosine_ratio(K, k):
    """Ti so inner/(||sum_S|| ||sum_bu||) dang dong.

    Voi 2 <= k < K: tu so va mau so (can cua tich hai norm2 bang
    nhau) cho ti so dung -1: sum_S = -sum_bu (zero-sum toan bo).
    Tra ve Fraction -1; k = K thi sum = 0, ti so khong xac dinh
    (tra ve None). Binh phuong ti so kiem chung duoc bang Fraction:
    inner^2 = ||sum_S||^2 ||sum_bu||^2 va inner < 0.
    """
    _check_k(K, k)
    if k == K:
        return None
    inner = subset_sum_inner_complement(K, k)
    prod = subset_sum_norm2(K, k) * subset_sum_norm2(K, K - k) \
        if K - k >= 2 else None
    if prod is None:
        # Phan bu co 1 lop: ||sum_bu||^2 = 1 theo dinh nghia truc tiep.
        prod = subset_sum_norm2(K, k) * Fraction(1)
    if inner * inner != prod or inner >= 0:
        raise ArithmeticError("zero-sum identity bi pha")
    return Fraction(-1)


def global_centering_report(K, k):
    """So sanh hinh hoc subset truoc/sau recentering, Fraction.

    - cosine_goc = -1/(K-1) (global centering cua model K lop);
    - cosine_recentered = -1/(k-1);
    - hieu = cosine_recentered - cosine_goc = -(K-k)/((k-1)(K-1));
    - khoang cach binh phuong cap lop: goc 2K/(K-1); recentered
      (chua chuan hoa) cung 2K/(K-1) vi recentering la phep tinh tien
      chung, khong doi khoang cach cap; recentered da chuan hoa
      2k/(k-1);
    - ti so inner recentered/goc = K/k; norm2 recentered o tren;
    - ||mean_S||^2, ||sum_S||^2, ti so cosine cua hai tong.
    """
    _check_k(K, k)
    cos_orig = Fraction(-1, K - 1)
    cos_rec = recentered_cosine(K, k)
    return {
        "K": K,
        "k": k,
        "cosine_original": cos_orig,
        "cosine_recentered": cos_rec,
        "cosine_difference": cos_rec - cos_orig,
        "inner_original": cos_orig,
        "inner_recentered": recentered_offdiag(K, k),
        "inner_ratio": recentered_offdiag(K, k) / cos_orig,
        "norm2_recentered": recentered_norm2(K, k),
        "mean_norm2": subset_mean_norm2(K, k),
        "sum_norm2": subset_sum_norm2(K, k),
        "sum_inner_complement": subset_sum_inner_complement(K, k),
        "sum_cosine_ratio": subset_sum_cosine_ratio(K, k),
        "dist2_original": Fraction(2 * K, K - 1),
        "dist2_recentered": 2 * (recentered_norm2(K, k)
                                 - recentered_offdiag(K, k)),
        "dist2_recentered_normalized": Fraction(2 * k, k - 1),
    }


# ----------------------------------------------------------------------
# Equiangularity error (lab tu dinh nghia tuong minh)
# ----------------------------------------------------------------------

def equiangularity_error_from_cosines(C):
    """Sai so equiangularity tu ma tran cosine C (k x k).

    Dinh nghia cua lab: muc tieu ETF k lop la cos = -1/(k-1) ngoai
    duong cheo. max_error = max_{i<j} |C[i][j] + 1/(k-1)|;
    rms_error = can cua trung binh binh phuong lech tren cac cap i<j.
    Neu C la Fraction thi max_error va rms_squared la Fraction chinh
    xac, rms_error la float (can bac hai).
    """
    k = _check_square(C, "C")
    target = Fraction(-1, k - 1)
    devs = []
    for i in range(k):
        for j in range(i + 1, k):
            devs.append(C[i][j] - target)
    if all(isinstance(d, (Fraction, int)) and not isinstance(d, bool)
           for d in devs):
        devs = [Fraction(d) for d in devs]
        max_err = max(abs(d) for d in devs)
        rms_sq = sum(d * d for d in devs) / len(devs)
        return {
            "k": k,
            "target": target,
            "max_error": max_err,
            "rms_squared": rms_sq,
            "rms_error": math.sqrt(float(rms_sq)),
            "pairs": len(devs),
        }
    devs = [float(d) for d in devs]
    rms_sq = sum(d * d for d in devs) / len(devs)
    return {
        "k": k,
        "target": float(target),
        "max_error": max(abs(d) for d in devs),
        "rms_squared": rms_sq,
        "rms_error": math.sqrt(rms_sq),
        "pairs": len(devs),
    }


def equiangularity_error(G):
    """Equiangularity error tu Gram G.

    Neu norm bang nhau va Gram huu ti thi cosine exact (Fraction);
    nguoc lai cosine float. ETF dung cho error dung 0.
    """
    k = _check_square(G)
    try:
        C = cosine_matrix(G, exact=True)
    except ValueError:
        C = cosine_matrix(G, exact=False)
    return equiangularity_error_from_cosines(C)


# ----------------------------------------------------------------------
# Toa do da scale, nhieu huu ti, diem mu / do nhay cua metric
# ----------------------------------------------------------------------

def scaled_etf_coordinates(K):
    """w_i = e_i - (1/K) 1 trong R^K, Fraction.

    v_i = sqrt(K/(K-1)) w_i la ETF unit-norm; lam viec tren w bo duoc
    can chung, cosine giu nguyen, Gram(w) = ((K-1)/K) gram_etf(K).
    """
    _check_K(K)
    return [[(Fraction(1) if i == j else Fraction(0)) - Fraction(1, K)
             for j in range(K)] for i in range(K)]


def gram_from_coordinates(coords):
    """Gram tu danh sach vector (Fraction hoac float)."""
    if len(coords) < 2:
        raise ValueError("can it nhat 2 vector")
    dim = len(coords[0])
    for v in coords:
        if len(v) != dim:
            raise ValueError("cac vector phai cung chieu")
    return [[sum(coords[i][t] * coords[j][t] for t in range(dim))
             for j in range(len(coords))] for i in range(len(coords))]


def recenter_coordinates(coords):
    """Tru vector trung binh khoi tung vector (giu kieu so)."""
    if len(coords) < 2:
        raise ValueError("can it nhat 2 vector")
    n, dim = len(coords), len(coords[0])
    mean = [sum(coords[i][t] for i in range(n)) / n for t in range(dim)]
    return [[coords[i][t] - mean[t] for t in range(dim)]
            for i in range(n)]


def perturb_coordinates(K, eps, seed):
    """Toa do w_i cong nhieu huu ti seed: eps * u, u_j = m/1000 voi
    m nguyen deu trong [-1000, 1000] (random.Random(seed)).

    eps la Fraction >= 0. Tra ve toa do Fraction chinh xac; eps = 0
    cho lai dung scaled_etf_coordinates(K).
    """
    _check_K(K)
    eps = _as_fraction(eps, "eps")
    if eps < 0:
        raise ValueError("eps phai >= 0")
    rng = random.Random(seed)
    base = scaled_etf_coordinates(K)
    return [[base[i][j] + eps * Fraction(rng.randint(-1000, 1000), 1000)
             for j in range(K)] for i in range(K)]


def perturbed_subset_error(K, S, eps, seed):
    """Equiangularity error cua subset S sau nhieu toa do + recenter.

    Quy trinh lab dinh nghia: nhieu huu ti seed vao toa do da scale
    cua ca K lop, lay subset S, recenter, roi tinh cosine (float,
    tuong duong renormalize tung vector) va equiangularity error
    theo k = |S|. eps = 0 cho error 0 (subset closure).
    """
    S = tuple(S)
    subset_gram(K, S)  # kiem tra S hop le
    coords = perturb_coordinates(K, eps, seed)
    sub = [coords[i] for i in S]
    rec = recenter_coordinates(sub)
    G = [[float(x) for x in row] for row in gram_from_coordinates(rec)]
    return equiangularity_error(G)


def suppression_translation_cosine(K, k, t):
    """Cosine cua x_i(t) = v_i - t * mean_S, t Fraction trong [0, 1].

    Mo hinh lab: t = 0 la suppression chua dong vao hinh hoc goc
    (global centering con nguyen, cosine -1/(K-1)); t = 1 la da
    recenter day du (cosine -1/(k-1)). Dang dong Fraction:
    mu = ||mean_S||^2 = <v_i, mean_S> = (K-k)/(k(K-1));
    <x_i, x_i> = 1 - 2 t mu + t^2 mu;
    <x_i, x_j> = -1/(K-1) - 2 t mu + t^2 mu (i != j);
    cosine = ti so hai bieu thuc tren (norm bang nhau).
    """
    _check_k(K, k)
    t = _as_fraction(t, "t")
    if not 0 <= t <= 1:
        raise ValueError("t phai trong [0, 1]")
    mu = subset_mean_norm2(K, k)
    diag = 1 - 2 * t * mu + t * t * mu
    off = Fraction(-1, K - 1) - 2 * t * mu + t * t * mu
    return off / diag


def suppression_translation_error(K, k, t):
    """|cosine(t) + 1/(k-1)| chinh xac (Fraction) cho mo hinh tren."""
    cos_t = suppression_translation_cosine(K, k, t)
    return abs(cos_t - Fraction(-1, k - 1))


def noisy_gram_interpolation_errors(K, S, eps, seed, ts):
    """Noi suy Gram: G(t) = (1-t) G_nhieu_chuan_hoa + t G_ETF_k.

    G_nhieu_chuan_hoa la ma tran cosine (float) cua subset da nhieu
    va recenter; G_ETF_k la Gram ETF k lop. Vi lech khoi muc tieu
    tuyen tinh theo (1-t), max/RMS error bang (1-t) lan error tai
    t = 0: metric nhay tuyen tinh voi phan nhieu con lai. Tra ve
    danh sach dict {t, max_error, rms_error} theo thu tu ts.
    """
    S = tuple(S)
    k = len(S)
    subset_gram(K, S)
    coords = perturb_coordinates(K, eps, seed)
    rec = recenter_coordinates([coords[i] for i in S])
    G = [[float(x) for x in row] for row in gram_from_coordinates(rec)]
    C_noisy = cosine_matrix(G, exact=False)
    G_etf = [[float(x) for x in row] for row in gram_etf(k)]
    out = []
    for t in ts:
        tf = float(t)
        if not 0.0 <= tf <= 1.0:
            raise ValueError("t phai trong [0, 1]")
        C = [[(1.0 - tf) * C_noisy[i][j] + tf * G_etf[i][j]
              for j in range(k)] for i in range(k)]
        err = equiangularity_error_from_cosines(C)
        out.append({"t": tf, "max_error": err["max_error"],
                    "rms_error": err["rms_error"]})
    return out


def norm_heterogeneity_error(K, S, scales):
    """Nhan tung vector subset da recenter voi he so duong khac nhau.

    Cosine khong doi nen equiangularity error van dung 0 (Fraction):
    metric mu voi do lech norm giua cac lop. scales la Fraction > 0.
    """
    S = tuple(S)
    subset_gram(K, S)
    if len(scales) != len(S):
        raise ValueError("scales phai cung do dai voi S")
    scales = [_as_fraction(s, "scale") for s in scales]
    if any(s <= 0 for s in scales):
        raise ValueError("scale phai duong")
    coords = scaled_etf_coordinates(K)
    rec = recenter_coordinates([coords[i] for i in S])
    scaled = [[scales[i] * x for x in rec[i]] for i in range(len(S))]
    G = gram_from_coordinates(scaled)
    # Norm khac nhau: cosine float; nhung cos^2 co dau la Fraction.
    return {
        "error": equiangularity_error(G),
        "cosine_squared_signed": cosine_squared_signed(G),
        "target_cosine": Fraction(-1, len(S) - 1),
    }


# ----------------------------------------------------------------------
# Lop la / translation energy (mo hinh lab tu dinh nghia)
# ----------------------------------------------------------------------

def unknown_class_mean_inner(K, translation_energy):
    """Mean inner product lop la - lop huan luyen, mo hinh cua lab.

    Mo hinh tuong minh (KHONG phai cong thuc cua tac gia): K lop huan
    luyen co mean m_i = v_i + c, v_i la simplex ETF da center
    (sum v_i = 0), c la vector tinh tien chung, E = ||c||^2 la
    'translation energy' theo dinh nghia cua lab. Lop la co mean u
    thoa zero-sum toan bo (sum_i m_i + u) / (K+1) = 0, tuc u = -K c.
    Khi do (1/K) sum_i <m_i, u> = <c, u> = -K E: am khi E > 0,
    tuyen tinh theo E voi he so -K. Tung cap <m_i, u> =
    -K <v_i, c> - K E, bang nhau moi i chi khi c truc giao moi v_i.
    """
    _check_K(K)
    E = _as_fraction(translation_energy, "translation_energy")
    if E < 0:
        raise ValueError("translation_energy phai >= 0")
    return -K * E


def unknown_class_coordinate_check(K, gamma):
    """Kiem chung mo hinh lop la bang toa do Fraction truc tiep.

    Dung toa do da scale w_i va c = gamma * 1 (truc giao moi w_i vi
    tong toa do cua w_i bang 0), m_i = w_i + c, u = -K c.
    E = ||c||^2 = K gamma^2. Tra ve mean inner truc tiep, tung cap,
    va gia tri dang dong -K E de doi chieu.
    """
    _check_K(K)
    gamma = _as_fraction(gamma, "gamma")
    w = scaled_etf_coordinates(K)
    c = [gamma] * K
    u = [-K * gamma] * K
    pairs = []
    for i in range(K):
        m = [w[i][j] + c[j] for j in range(K)]
        pairs.append(sum(m[j] * u[j] for j in range(K)))
    E = sum(x * x for x in c)
    return {
        "K": K,
        "gamma": gamma,
        "translation_energy": E,
        "pair_inners": pairs,
        "mean_inner_direct": sum(pairs) / K,
        "mean_inner_closed_form": unknown_class_mean_inner(K, E),
        "unknown_norm2": sum(x * x for x in u),
    }


# ----------------------------------------------------------------------
# Mo phong feature NC (float, seed co dinh; dinh nghia cua lab)
# ----------------------------------------------------------------------

def _unit_etf_coordinates(K):
    scale = math.sqrt(K / (K - 1))
    return [[scale * float(x) for x in row]
            for row in scaled_etf_coordinates(K)]


def simulate_nc(K, n_per_class, sigma, seed, retained=None,
                n_test_per_class=200):
    """Mo phong feature: x = v_y + sigma * N(0, I_K), seed co dinh.

    Dinh nghia cua lab (NC1-style, khong khang dinh trung quy uoc
    cua bat ky bai bao nao):
    - within = trung binh tren mau huan luyen cua ||x - mean_lop||^2
      (mean_lop la empirical mean cua lop do);
    - between = trung binh tren cac lop cua
      ||mean_lop - mean_toan_cuc||^2;
    - ratio = within / between;
    - accuracy: nearest-class-mean tren tap test doc lap (cung seed
      stream), chi tren cac lop trong `retained` (mac dinh moi lop);
      empirical mean dung de phan loai lay tu mau huan luyen cua
      cac lop giu lai;
    - equiangularity error cua empirical means cac lop giu lai sau
      khi recenter (cosine float).
    sigma = 0 cho within = 0, accuracy = 1, error = 0 (sai so float).
    """
    _check_K(K)
    if not isinstance(n_per_class, int) or n_per_class < 1:
        raise ValueError("n_per_class phai la so nguyen >= 1")
    if sigma < 0:
        raise ValueError("sigma phai >= 0")
    if retained is None:
        retained = tuple(range(K))
    retained = tuple(retained)
    subset_gram(K, retained)
    rng = random.Random(seed)
    centers = _unit_etf_coordinates(K)

    train = {i: [] for i in range(K)}
    for i in range(K):
        for _ in range(n_per_class):
            train[i].append([centers[i][j] + sigma * rng.gauss(0.0, 1.0)
                             for j in range(K)])
    means = {}
    for i in range(K):
        means[i] = [sum(x[j] for x in train[i]) / n_per_class
                    for j in range(K)]
    global_mean = [sum(means[i][j] for i in range(K)) / K
                   for j in range(K)]
    within = 0.0
    for i in range(K):
        for x in train[i]:
            within += sum((x[j] - means[i][j]) ** 2 for j in range(K))
    within /= (K * n_per_class)
    between = sum(sum((means[i][j] - global_mean[j]) ** 2
                      for j in range(K)) for i in range(K)) / K

    correct = 0
    total = 0
    for i in retained:
        for _ in range(n_test_per_class):
            x = [centers[i][j] + sigma * rng.gauss(0.0, 1.0)
                 for j in range(K)]
            pred = min(retained,
                       key=lambda c: sum((x[j] - means[c][j]) ** 2
                                         for j in range(K)))
            total += 1
            if pred == i:
                correct += 1

    rec = recenter_coordinates([means[i] for i in retained])
    err = equiangularity_error(gram_from_coordinates(rec))
    return {
        "K": K,
        "k_retained": len(retained),
        "n_per_class": n_per_class,
        "sigma": sigma,
        "within": within,
        "between": between,
        "ratio": within / between if between > 0 else float("inf"),
        "accuracy": correct / total if total else 0.0,
        "equi_max_error": err["max_error"],
        "equi_rms_error": err["rms_error"],
    }


# ----------------------------------------------------------------------
# Classifier alignment (phu, lab tu dinh nghia)
# ----------------------------------------------------------------------

def classifier_alignment(K):
    """W co hang la v_i (unit ETF), bias 0, feature = v_y.

    Logit dung = 1, logit sai = -1/(K-1), gap = K/(K-1) (Fraction).
    Le hinh hoc toi bien quyet dinh cap (y, j):
    gap / ||v_y - v_j|| = sqrt(K/(2(K-1))) (float).
    cos(W_i, v_i) = 1 theo dinh nghia (alignment hoan hao).
    """
    _check_K(K)
    gap = Fraction(K, K - 1)
    return {
        "K": K,
        "logit_correct": Fraction(1),
        "logit_wrong": Fraction(-1, K - 1),
        "logit_gap": gap,
        "geometric_margin": math.sqrt(K / (2 * (K - 1))),
        "alignment_cosine": Fraction(1),
    }


def subset_classifier_gaps(K, k):
    """Gap logit cua subset k lop theo ba quy uoc trong so.

    - W = v_i goc (global centering): gap K/(K-1);
    - W = v_i - mean_S (recenter, chua chuan hoa): logit dung =
      norm2, logit sai = offdiag, gap = norm2 - offdiag = K/(K-1),
      khong doi;
    - W = recentered da chuan hoa unit (ETF k lop): gap k/(k-1),
      lon hon khi k < K.
    """
    _check_k(K, k)
    return {
        "K": K,
        "k": k,
        "gap_original": Fraction(K, K - 1),
        "gap_recentered_unnormalized":
            recentered_norm2(K, k) - recentered_offdiag(K, k),
        "gap_recentered_normalized": Fraction(k, k - 1),
    }
