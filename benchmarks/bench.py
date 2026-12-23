"""Benchmark etfsubset-lab: 8 bang, seed co dinh, thu vien chuan.

Chay tu thu muc goc repo:  python3 benchmarks/bench.py
Moi so lieu in ra deu tinh truc tiep tu etfsubset.core khi chay;
bang 1-3, 5, 6 la Fraction chinh xac, bang 4, 7, 8 co float
(nhieu/mo phong seed co dinh).
"""

import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from etfsubset.core import (  # noqa: E402
    census_upto,
    equiangularity_error,
    global_centering_report,
    gram_etf,
    noisy_gram_interpolation_errors,
    norm_heterogeneity_error,
    perturbed_subset_error,
    recentered_gram,
    simulate_nc,
    subset_classifier_gaps,
    subset_gram,
    suppression_translation_cosine,
    suppression_translation_error,
    unknown_class_coordinate_check,
    unknown_class_mean_inner,
)


def frac(x):
    if x is None:
        return "n/a"
    if isinstance(x, Fraction):
        return "%s (~%.4f)" % (x, float(x)) if x.denominator != 1 \
            else str(x.numerator)
    return str(x)


def table1_census():
    print("=" * 78)
    print("Bang 1. Census subset closure: moi tap con, K = 2..12 "
          "(Fraction chinh xac)")
    print("=" * 78)
    print("%4s %14s %22s %12s %8s" % ("K", "so tap con",
                                       "max lech cosine",
                                       "norm bang", "dat"))
    total = 0
    for r in census_upto(12):
        total += r["total_subsets"]
        print("%4d %14d %22s %12s %8s" % (
            r["K"], r["total_subsets"],
            frac(r["max_cosine_deviation"]),
            r["norms_equal"], r["all_ok"]))
    print("Tong so tap con da kiem chung (K=2..12): %d" % total)
    print()


def table2_global_centering():
    print("=" * 78)
    print("Bang 2. Global centering va zero-sum, K = 10, k = 2..10 "
          "(Fraction)")
    print("=" * 78)
    print("%3s %14s %14s %14s %14s %10s %10s" % (
        "k", "cos goc", "cos recenter", "hieu",
        "||mean_S||^2", "dist2 goc", "dist2 rec."))
    for k in range(2, 11):
        r = global_centering_report(10, k)
        print("%3d %14s %14s %14s %14s %10s %10s" % (
            k, frac(r["cosine_original"]),
            frac(r["cosine_recentered"]),
            frac(r["cosine_difference"]),
            frac(r["mean_norm2"]),
            frac(r["dist2_original"]),
            frac(r["dist2_recentered"])))
    print("Ti so inner recentered/goc = K/k; ti so cosine "
          "(sum_S, sum_phan_bu) = -1 voi k < K (sum_S = -sum_bu);")
    print("dist2 cap lop khong doi khi recenter (tinh tien chung), "
          "dist2 da chuan hoa = 2k/(k-1).")
    gaps = subset_classifier_gaps(10, 4)
    print("Classifier gap K=10,k=4: goc %s, recenter chua chuan hoa "
          "%s, recenter da chuan hoa %s."
          % (frac(gaps["gap_original"]),
             frac(gaps["gap_recentered_unnormalized"]),
             frac(gaps["gap_recentered_normalized"])))
    print()


def table3_blind_spots():
    print("=" * 78)
    print("Bang 3. Diem mu cua equiangularity error (K = 10, k = 4): "
          "error = 0 o dau")
    print("=" * 78)
    genuine = equiangularity_error(gram_etf(4))
    suppression = equiangularity_error(
        recentered_gram(subset_gram(10, (0, 1, 2, 3))))
    suppression_other_k = equiangularity_error(
        recentered_gram(subset_gram(7, (0, 2, 4, 6))))
    hetero = norm_heterogeneity_error(
        10, (0, 1, 2, 3),
        [Fraction(1), Fraction(2), Fraction(1, 3), Fraction(5)])
    rows = [
        ("Retrain that: ETF 4 lop", genuine),
        ("Suppression: subset K=10 + recenter", suppression),
        ("Suppression tu K=7 khac, cung k=4", suppression_other_k),
        ("Norm lech nhau (scale 1, 2, 1/3, 5)", hetero["error"]),
    ]
    print("%44s %16s %16s" % ("truong hop", "max error", "RMS error"))
    for name, err in rows:
        print("%44s %16s %16.3e" % (name, frac(err["max_error"])
                                    if isinstance(err["max_error"],
                                                  Fraction)
                                    else "%.3e" % err["max_error"],
                                    err["rms_error"]))
    print("Metric chi thay cosine Gram: mu voi K goc, tap lop da bo, "
          "scale tung lop, xoay/tinh tien sau recenter.")
    print()


def table4_noise():
    print("=" * 78)
    print("Bang 4. Do nhay voi nhieu toa do huu ti (K = 10, k = 5, "
          "seed 42) va noi suy Gram ve ETF")
    print("=" * 78)
    print("%10s %16s %16s" % ("eps", "max error", "RMS error"))
    for eps in (Fraction(0), Fraction(1, 100), Fraction(1, 20),
                Fraction(1, 10), Fraction(1, 5), Fraction(2, 5)):
        err = perturbed_subset_error(10, tuple(range(5)), eps, seed=42)
        print("%10s %16.6f %16.6f" % (frac(eps), err["max_error"],
                                      err["rms_error"]))
    print("Noi suy G(t) = (1-t) G_nhieu(eps=1/10, seed 3) + t G_ETF_5:")
    print("%10s %16s %16s" % ("t", "max error", "RMS error"))
    for row in noisy_gram_interpolation_errors(
            10, tuple(range(5)), Fraction(1, 10), seed=3,
            ts=[0.0, 0.25, 0.5, 0.75, 1.0]):
        print("%10.2f %16.6f %16.6f" % (row["t"], row["max_error"],
                                        row["rms_error"]))
    print("Error giam tuyen tinh theo (1-t): metric nhay voi phan "
          "nhieu huong con lai.")
    print()


def table5_incomplete_centering():
    print("=" * 78)
    print("Bang 5. Centering chua day du x_i(t) = v_i - t*mean_S "
          "(K = 12, k = 5, Fraction)")
    print("=" * 78)
    print("%6s %20s %20s" % ("t", "cosine(t)", "error"))
    for t10 in range(0, 11, 2):
        t = Fraction(t10, 10)
        print("%6s %20s %20s" % (
            frac(t),
            frac(suppression_translation_cosine(12, 5, t)),
            frac(suppression_translation_error(12, 5, t))))
    print("t=0: cosine goc -1/11; t=1: -1/4 dung ETF 5 lop. "
          "Metric bat duoc centering chua xong.")
    print()


def table6_unknown_class():
    print("=" * 78)
    print("Bang 6. Lop la, mo hinh lab: u = -K c, mean inner = -K*E "
          "(K = 10, Fraction)")
    print("=" * 78)
    print("%14s %20s %20s" % ("E = ||c||^2", "mean inner -K*E",
                               "kiem chung toa do"))
    for gamma in (Fraction(0), Fraction(1, 10), Fraction(1, 5),
                  Fraction(1, 2), Fraction(1)):
        check = unknown_class_coordinate_check(10, gamma)
        E = check["translation_energy"]
        print("%14s %20s %20s" % (
            frac(E), frac(unknown_class_mean_inner(10, E)),
            frac(check["mean_inner_direct"])))
    print("gamma la he so cua c = gamma*1 trong toa do da scale, "
          "E = K gamma^2. Am va tuyen tinh theo E khi E > 0.")
    print("Day la mo hinh lab tu dinh nghia, khong phai cong thuc "
          "cua tac gia.")
    print()


def table7_nc_sigma():
    print("=" * 78)
    print("Bang 7. Mo phong feature NC: x = v_y + sigma*N(0,I), "
          "K = 10, n = 100/lop, seed 2026")
    print("=" * 78)
    print("%8s %12s %12s %12s %12s %16s" % (
        "sigma", "within", "between", "within/betw",
        "NCM acc", "equi max err"))
    for sigma in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        r = simulate_nc(10, 100, sigma, seed=2026,
                        n_test_per_class=200)
        print("%8.2f %12.4f %12.4f %12.4f %12.4f %16.6f" % (
            sigma, r["within"], r["between"], r["ratio"],
            r["accuracy"], r["equi_max_error"]))
    print("within/between la dinh nghia NC1-style cua lab (xem "
          "docstring simulate_nc).")
    print()


def table8_empirical_subset():
    print("=" * 78)
    print("Bang 8. Subset empirical: K = 10 giu k = 5 lop, "
          "sigma = 0.3, seed 99, n mau/lop thay doi")
    print("=" * 78)
    print("%10s %14s %16s %16s %12s" % (
        "n/lop", "NCM acc (k=5)", "equi max err",
        "equi RMS err", "within/betw"))
    for n in (5, 20, 50, 100, 400, 1000):
        r = simulate_nc(10, n, 0.3, seed=99, retained=tuple(range(5)),
                        n_test_per_class=200)
        print("%10d %14.4f %16.6f %16.6f %12.4f" % (
            n, r["accuracy"], r["equi_max_error"],
            r["equi_rms_error"], r["ratio"]))
    print("Empirical mean tien ve ETF khi n tang: error giam theo "
          "nhieu trung binh hoa ~ sigma/sqrt(n).")
    print()


def main():
    table1_census()
    table2_global_centering()
    table3_blind_spots()
    table4_noise()
    table5_incomplete_centering()
    table6_unknown_class()
    table7_nc_sigma()
    table8_empirical_subset()


if __name__ == "__main__":
    main()
