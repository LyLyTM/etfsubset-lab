"""Test cho etfsubset.core. Chay: python3 -m unittest discover -s tests -v

Nhieu test dung oracle doc lap: tinh truc tiep bang toa do, brute
force tap con nho, nhan ma tran thu cong, thay vi tin dang dong.
"""

import math
import unittest
from fractions import Fraction
from itertools import combinations

from etfsubset.core import (
    census,
    census_upto,
    centering_matrix,
    classifier_alignment,
    cosine_matrix,
    cosine_squared_signed,
    equiangularity_error,
    equiangularity_error_from_cosines,
    etf_eigenvalues,
    global_centering_report,
    gram_etf,
    gram_from_coordinates,
    noisy_gram_interpolation_errors,
    norm_heterogeneity_error,
    perturbed_subset_error,
    psd_certificate,
    recenter_coordinates,
    recentered_cosine,
    recentered_gram,
    recentered_norm2,
    recentered_offdiag,
    scaled_etf_coordinates,
    simulate_nc,
    subset_classifier_gaps,
    subset_gram,
    subset_mean_norm2,
    subset_sum_cosine_ratio,
    subset_sum_norm2,
    suppression_translation_cosine,
    suppression_translation_error,
    unknown_class_coordinate_check,
    unknown_class_mean_inner,
)


def oracle_recentered_gram_from_coords(K, S):
    """Oracle: toa do w_i, tru trung binh subset, Gram truc tiep.

    Gram(w) = ((K-1)/K) Gram(v) nen ket qua oracle bang
    ((K-1)/K) * H G_S H.
    """
    w = scaled_etf_coordinates(K)
    rec = recenter_coordinates([w[i] for i in S])
    return gram_from_coordinates(rec)


class TestGramETF(unittest.TestCase):
    def test_gram_entries(self):
        G = gram_etf(4)
        for i in range(4):
            self.assertEqual(G[i][i], Fraction(1))
            for j in range(4):
                if i != j:
                    self.assertEqual(G[i][j], Fraction(-1, 3))

    def test_gram_k2(self):
        self.assertEqual(gram_etf(2),
                         [[Fraction(1), Fraction(-1)],
                          [Fraction(-1), Fraction(1)]])

    def test_gram_invalid(self):
        for bad in (0, 1, -3, 2.5, "4", True):
            with self.assertRaises(ValueError):
                gram_etf(bad)

    def test_eigenvalues_and_psd(self):
        for K in range(2, 11):
            self.assertEqual(
                etf_eigenvalues(K),
                ((Fraction(0), 1), (Fraction(K, K - 1), K - 1)))
            cert = psd_certificate(K)
            self.assertTrue(cert["psd"])
            self.assertTrue(cert["row_sums_zero"])
            self.assertTrue(cert["complement_basis_ok"])
            self.assertEqual(cert["rank"], K - 1)

    def test_eigen_oracle_manual_multiply(self):
        # Oracle: nhan G voi vector bat ky co tong 0 phai ra lam * x.
        K = 5
        G = gram_etf(K)
        x = [Fraction(1), Fraction(-2), Fraction(3),
             Fraction(-1), Fraction(-1)]
        self.assertEqual(sum(x), 0)
        Gx = [sum(G[i][j] * x[j] for j in range(K)) for i in range(K)]
        self.assertEqual(Gx, [Fraction(K, K - 1) * v for v in x])

    def test_scaled_coordinates_gram(self):
        for K in (2, 3, 7, 10):
            Gw = gram_from_coordinates(scaled_etf_coordinates(K))
            G = gram_etf(K)
            factor = Fraction(K - 1, K)
            for i in range(K):
                for j in range(K):
                    self.assertEqual(Gw[i][j], factor * G[i][j])
            # Tong toa do moi w_i bang 0.
            for w in scaled_etf_coordinates(K):
                self.assertEqual(sum(w), 0)


class TestSubsetClosure(unittest.TestCase):
    def test_recentered_closed_forms(self):
        for K in range(2, 13):
            for k in range(2, K + 1):
                self.assertEqual(recentered_cosine(K, k),
                                 Fraction(-1, k - 1))
                self.assertEqual(
                    recentered_offdiag(K, k) / recentered_norm2(K, k),
                    Fraction(-1, k - 1))

    def test_recentered_gram_matches_hgh_and_oracle(self):
        for K, S in [(5, (0, 2, 4)), (6, (1, 3)), (4, (0, 1, 2, 3)),
                     (7, (0, 3, 5, 6)), (3, (0, 2))]:
            R = recentered_gram(subset_gram(K, S))
            k = len(S)
            for i in range(k):
                self.assertEqual(R[i][i], recentered_norm2(K, k))
                for j in range(k):
                    if i != j:
                        self.assertEqual(R[i][j],
                                         recentered_offdiag(K, k))
            oracle = oracle_recentered_gram_from_coords(K, S)
            factor = Fraction(K - 1, K)
            for i in range(k):
                for j in range(k):
                    self.assertEqual(oracle[i][j], factor * R[i][j])

    def test_k_equals_K_recentering_is_identity_on_gram(self):
        for K in (2, 3, 8):
            self.assertEqual(recentered_gram(gram_etf(K)), gram_etf(K))
            self.assertEqual(recentered_norm2(K, K), Fraction(1))

    def test_k2_cosine_minus_one(self):
        for K in range(2, 11):
            self.assertEqual(recentered_cosine(K, 2), Fraction(-1))
            R = recentered_gram(subset_gram(K, (0, K - 1)))
            self.assertEqual(R[0][0], -R[0][1])

    def test_census_small_bruteforce_oracle(self):
        # Oracle brute force doc lap cho K nho, dem bang tay cong thuc.
        for K in range(2, 8):
            result = census(K)
            expected_total = sum(
                len(list(combinations(range(K), k)))
                for k in range(2, K + 1))
            self.assertEqual(result["total_subsets"], expected_total)
            self.assertEqual(result["total_subsets"], 2 ** K - K - 1)
            self.assertEqual(result["max_cosine_deviation"], Fraction(0))
            self.assertTrue(result["norms_equal"])
            self.assertTrue(result["all_ok"])

    def test_census_upto_12(self):
        results = census_upto(12)
        self.assertEqual([r["K"] for r in results], list(range(2, 13)))
        for r in results:
            self.assertTrue(r["all_ok"])
            self.assertEqual(r["max_cosine_deviation"], Fraction(0))
        self.assertEqual(results[-1]["total_subsets"], 2 ** 12 - 13)

    def test_subset_gram_validation(self):
        with self.assertRaises(ValueError):
            subset_gram(5, (0,))
        with self.assertRaises(ValueError):
            subset_gram(5, (0, 0))
        with self.assertRaises(ValueError):
            subset_gram(5, (0, 5))
        with self.assertRaises(ValueError):
            subset_gram(5, (0, -1))

    def test_centering_matrix_idempotent_and_kills_ones(self):
        for k in (2, 3, 9):
            H = centering_matrix(k)
            HH = [[sum(H[i][t] * H[t][j] for t in range(k))
                   for j in range(k)] for i in range(k)]
            self.assertEqual(HH, H)
            self.assertEqual([sum(row) for row in H],
                             [Fraction(0)] * k)


class TestCosineAndError(unittest.TestCase):
    def test_cosine_exact_etf(self):
        C = cosine_matrix(gram_etf(6), exact=True)
        for i in range(6):
            for j in range(6):
                self.assertEqual(C[i][j],
                                 Fraction(1) if i == j
                                 else Fraction(-1, 5))

    def test_cosine_exact_rejects_unequal_norms(self):
        G = [[Fraction(4), Fraction(-1)], [Fraction(-1), Fraction(1)]]
        with self.assertRaises(ValueError):
            cosine_matrix(G, exact=True)
        C = cosine_matrix(G)
        self.assertAlmostEqual(C[0][1], -0.5)

    def test_cosine_squared_signed_oracle(self):
        G = [[Fraction(4), Fraction(-2)], [Fraction(-2), Fraction(9)]]
        S = cosine_squared_signed(G)
        self.assertEqual(S[0][1], Fraction(-1, 9))  # -( (-2)^2/(4*9) )
        self.assertEqual(S[0][0], Fraction(1))
        # Doi chieu float cosine.
        self.assertAlmostEqual(math.sqrt(abs(float(S[0][1]))),
                               abs(cosine_matrix(G)[0][1]))

    def test_equiangularity_zero_on_etf_and_recentered(self):
        for K in (2, 3, 10):
            err = equiangularity_error(gram_etf(K))
            self.assertEqual(err["max_error"], Fraction(0))
            self.assertEqual(err["rms_squared"], Fraction(0))
        err = equiangularity_error(
            recentered_gram(subset_gram(9, (0, 2, 5, 8))))
        self.assertEqual(err["max_error"], Fraction(0))
        self.assertEqual(err["target"], Fraction(-1, 3))

    def test_equiangularity_known_value(self):
        # k=3, muc tieu -1/2; cosine ngoai cheo 0, -1/2, -1/2.
        C = [[Fraction(1), Fraction(0), Fraction(-1, 2)],
             [Fraction(0), Fraction(1), Fraction(-1, 2)],
             [Fraction(-1, 2), Fraction(-1, 2), Fraction(1)]]
        err = equiangularity_error_from_cosines(C)
        self.assertEqual(err["max_error"], Fraction(1, 2))
        self.assertEqual(err["rms_squared"], Fraction(1, 12))
        self.assertAlmostEqual(err["rms_error"], math.sqrt(1 / 12))

    def test_norm_heterogeneity_blind_spot(self):
        out = norm_heterogeneity_error(
            8, (0, 1, 3, 6),
            [Fraction(1), Fraction(2), Fraction(1, 3), Fraction(5)])
        self.assertAlmostEqual(float(out["error"]["max_error"]), 0.0,
                               places=12)
        # cos^2 co dau exact: muc tieu -1/3 -> -(1/9).
        S = out["cosine_squared_signed"]
        for i in range(4):
            for j in range(4):
                if i != j:
                    self.assertEqual(S[i][j], Fraction(-1, 9))


class TestGlobalCentering(unittest.TestCase):
    def test_report_closed_forms(self):
        for K, k in [(10, 2), (10, 5), (10, 10), (3, 2), (12, 7)]:
            r = global_centering_report(K, k)
            self.assertEqual(r["cosine_original"], Fraction(-1, K - 1))
            self.assertEqual(r["cosine_recentered"], Fraction(-1, k - 1))
            self.assertEqual(
                r["cosine_difference"],
                Fraction(-(K - k), (k - 1) * (K - 1)))
            self.assertEqual(r["inner_ratio"], Fraction(K, k))
            # Recentering khong doi khoang cach cap (chua chuan hoa).
            self.assertEqual(r["dist2_recentered"], r["dist2_original"])
            self.assertEqual(r["dist2_original"], Fraction(2 * K, K - 1))
            self.assertEqual(r["dist2_recentered_normalized"],
                             Fraction(2 * k, k - 1))

    def test_zero_sum_oracle_from_gram(self):
        # Oracle: ||sum_S + sum_bu||^2 tinh thang tu Gram mo rong = 0.
        for K, k in [(7, 3), (7, 6), (5, 2), (9, 9)]:
            S = tuple(range(k))
            C = tuple(range(k, K))
            G = gram_etf(K)
            total2 = sum(G[i][j] for i in range(K) for j in range(K))
            self.assertEqual(total2, Fraction(0))
            sum_s2 = sum(G[i][j] for i in S for j in S)
            self.assertEqual(sum_s2, subset_sum_norm2(K, k))
            if C:
                inner = sum(G[i][j] for i in S for j in C)
                sum_c2 = sum(G[i][j] for i in C for j in C)
                self.assertEqual(sum_s2 + 2 * inner + sum_c2, Fraction(0))
                self.assertEqual(sum_s2, sum_c2)
            self.assertEqual(subset_mean_norm2(K, k),
                             subset_sum_norm2(K, k) / (k * k))

    def test_sum_cosine_ratio(self):
        for K in range(3, 11):
            for k in range(2, K):
                self.assertEqual(subset_sum_cosine_ratio(K, k),
                                 Fraction(-1))
        self.assertIsNone(subset_sum_cosine_ratio(5, 5))


class TestNoiseAndSuppression(unittest.TestCase):
    def test_perturb_zero_eps_is_exact(self):
        err = perturbed_subset_error(8, (0, 2, 4, 7), Fraction(0), seed=1)
        self.assertAlmostEqual(float(err["max_error"]), 0.0, places=12)

    def test_perturb_positive_eps_error_positive_and_grows(self):
        small = perturbed_subset_error(10, tuple(range(5)),
                                       Fraction(1, 100), seed=42)
        large = perturbed_subset_error(10, tuple(range(5)),
                                       Fraction(1, 5), seed=42)
        self.assertGreater(small["max_error"], 0.0)
        self.assertGreater(large["max_error"], small["max_error"])

    def test_perturb_reproducible_seed(self):
        a = perturbed_subset_error(9, (0, 1, 4, 8), Fraction(1, 20),
                                   seed=7)
        b = perturbed_subset_error(9, (0, 1, 4, 8), Fraction(1, 20),
                                   seed=7)
        self.assertEqual(a["max_error"], b["max_error"])

    def test_suppression_translation_endpoints_and_oracle(self):
        K, k = 10, 4
        self.assertEqual(suppression_translation_cosine(K, k, 0),
                         Fraction(-1, K - 1))
        self.assertEqual(suppression_translation_cosine(K, k, 1),
                         Fraction(-1, k - 1))
        self.assertEqual(suppression_translation_error(K, k, 1),
                         Fraction(0))
        self.assertEqual(suppression_translation_error(K, k, 0),
                         Fraction(K - k, (k - 1) * (K - 1)))
        # Oracle toa do: x_i(t) tren w_i da scale, cosine khong doi scale.
        S = (0, 1, 2, 3)
        w = scaled_etf_coordinates(K)
        mean = [sum(w[i][j] for i in S) / k for j in range(K)]
        for t in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
            xs = [[w[i][j] - t * mean[j] for j in range(K)] for i in S]
            G = gram_from_coordinates(xs)
            C = cosine_matrix(G, exact=True)
            self.assertEqual(C[0][1],
                             suppression_translation_cosine(K, k, t))

    def test_suppression_error_monotone_decreasing(self):
        errs = [suppression_translation_error(12, 5, Fraction(t, 10))
                for t in range(11)]
        for a, b in zip(errs, errs[1:]):
            self.assertGreater(a, b)

    def test_noisy_gram_interpolation_linear(self):
        rows = noisy_gram_interpolation_errors(
            10, tuple(range(5)), Fraction(1, 10), seed=3,
            ts=[0.0, 0.25, 0.5, 0.75, 1.0])
        base = rows[0]["max_error"]
        self.assertGreater(base, 0.0)
        for row in rows:
            self.assertAlmostEqual(row["max_error"],
                                   (1.0 - row["t"]) * base, places=12)
        self.assertAlmostEqual(rows[-1]["max_error"], 0.0, places=12)


class TestUnknownClass(unittest.TestCase):
    def test_mean_inner_closed_form_linear_negative(self):
        for K in (2, 5, 10):
            self.assertEqual(unknown_class_mean_inner(K, Fraction(0)),
                             Fraction(0))
            self.assertEqual(unknown_class_mean_inner(K, Fraction(3, 7)),
                             Fraction(-3 * K, 7))
            a = unknown_class_mean_inner(K, Fraction(1, 5))
            b = unknown_class_mean_inner(K, Fraction(2, 5))
            self.assertEqual(b, 2 * a)
            self.assertLess(a, 0)

    def test_coordinate_check_oracle(self):
        for K, gamma in [(5, Fraction(1, 3)), (8, Fraction(-2, 5)),
                         (3, Fraction(1))]:
            out = unknown_class_coordinate_check(K, gamma)
            self.assertEqual(out["mean_inner_direct"],
                             out["mean_inner_closed_form"])
            self.assertEqual(out["translation_energy"], K * gamma * gamma)
            # c truc giao w_i nen tung cap bang nhau.
            self.assertTrue(all(p == out["pair_inners"][0]
                                for p in out["pair_inners"]))
            self.assertEqual(out["unknown_norm2"],
                             K * K * out["translation_energy"])

    def test_unknown_validation(self):
        with self.assertRaises(ValueError):
            unknown_class_mean_inner(5, Fraction(-1))


class TestSimulateNC(unittest.TestCase):
    def test_sigma_zero_perfect(self):
        out = simulate_nc(6, 20, 0.0, seed=11, retained=(0, 1, 2, 3),
                          n_test_per_class=50)
        self.assertAlmostEqual(out["within"], 0.0, places=12)
        self.assertAlmostEqual(out["accuracy"], 1.0)
        self.assertAlmostEqual(float(out["equi_max_error"]), 0.0,
                               places=9)
        # between: empirical mean = v_i, global mean = 0, ||v_i|| = 1.
        self.assertAlmostEqual(out["between"], 1.0, places=9)

    def test_sigma_increases_within_and_ratio(self):
        lo = simulate_nc(8, 60, 0.05, seed=5, n_test_per_class=100)
        hi = simulate_nc(8, 60, 0.5, seed=5, n_test_per_class=100)
        self.assertGreater(hi["within"], lo["within"])
        self.assertGreater(hi["ratio"], lo["ratio"])
        self.assertGreaterEqual(lo["accuracy"], hi["accuracy"])

    def test_more_samples_smaller_equi_error(self):
        few = simulate_nc(10, 5, 0.3, seed=9, retained=tuple(range(5)),
                          n_test_per_class=50)
        many = simulate_nc(10, 400, 0.3, seed=9,
                           retained=tuple(range(5)),
                           n_test_per_class=50)
        self.assertLess(many["equi_max_error"], few["equi_max_error"])

    def test_simulate_reproducible(self):
        a = simulate_nc(6, 30, 0.2, seed=123, n_test_per_class=50)
        b = simulate_nc(6, 30, 0.2, seed=123, n_test_per_class=50)
        self.assertEqual(a, b)


class TestClassifier(unittest.TestCase):
    def test_alignment_closed_form(self):
        for K in (2, 3, 10, 100):
            out = classifier_alignment(K)
            self.assertEqual(out["logit_gap"], Fraction(K, K - 1))
            self.assertEqual(out["alignment_cosine"], Fraction(1))
            self.assertAlmostEqual(
                out["geometric_margin"],
                math.sqrt(K / (2 * (K - 1))))

    def test_subset_gaps(self):
        for K, k in [(10, 4), (10, 10), (5, 2)]:
            gaps = subset_classifier_gaps(K, k)
            self.assertEqual(gaps["gap_original"], Fraction(K, K - 1))
            self.assertEqual(gaps["gap_recentered_unnormalized"],
                             Fraction(K, K - 1))
            self.assertEqual(gaps["gap_recentered_normalized"],
                             Fraction(k, k - 1))
            if k < K:
                self.assertGreater(gaps["gap_recentered_normalized"],
                                   gaps["gap_original"])


if __name__ == "__main__":
    unittest.main()
