import math
import pathlib
import numpy as np

def sieve_mangoldt(limit):
    spf = np.zeros(limit + 5, dtype=np.int32)
    lam = np.zeros(limit + 5, dtype=np.float64)
    is_p = np.zeros(limit + 5, dtype=np.bool_)
    for i in range(2, limit + 5):
        if spf[i] == 0:
            spf[i] = i
            is_p[i] = True
            lam[i] = math.log(i)
            pk = i * i
            while pk < limit + 5:
                lam[pk] = math.log(i)
                pk *= i
            if i * i < limit + 5:
                for j in range(i * i, limit + 5, i):
                    if spf[j] == 0:
                        spf[j] = i
    return spf, is_p, lam

def singular_series_n(n, spf, C2):
    if n % 2 == 0:
        return 0.0
    s = 2.0 * C2
    m = n
    while m > 1:
        p = int(spf[m])
        while m % p == 0:
            m //= p
        if p > 2:
            s *= (p - 1.0) / (p - 2.0)
    return s

def main():
    lines = []
    lines.append("=== AGULHA #1: Exact Anatomy of T_{Q,N}^*, V_diag, V_off, Support E_{Q,N}, and Linear Sum L(t) ===")

    C2 = 0.6601618158468695
    Y = 120_000
    max_m = 10 * Y + 10
    spf, is_p, lam = sieve_mangoldt(max_m)

    # Test across alpha = log(N)/log(Y) from 0.20 to 0.48 (covering [2*theta, 2*L] in prime_producing_sieves_2d!)
    lines.append(f"\n[1] Exact measurements at Y = {Y:,} (4Y = {4*Y:,}):")
    lines.append("  alpha |    N |     Q | V_main      | V_true      | V_diag      | V_off       | V_true/V_main | Bessel_full/V_m | Bessel_E/V_m | proj_frac ||Pf||^2/||f|_E||^2")

    for alpha in [0.20, 0.28, 0.35, 0.42, 0.48]:
        N = int(round(Y ** alpha))
        Q = Y // N
        # Ensure Q >= 2N so T_{Q,N} columns are strictly orthogonal!
        if Q < 2 * N:
            Q = 2 * N
        # Prime q in (Q, 2Q]
        qs = [q for q in range(Q + 1, 2 * Q + 1) if is_p[q]]
        log_qs = np.array([math.log(q) for q in qs], dtype=np.float64)
        Q2_norm = float(np.sum(log_qs ** 2))  # exact ||T_{Q,N}||^2

        # Odd n in (N, 2N]
        ns = [n for n in range(N + 1, 2 * N + 1) if n % 2 == 1]
        S_ns = np.array([singular_series_n(n, spf, C2) for n in ns], dtype=np.float64)

        # Compute exact R(n), exact V_true, exact V_diag, exact V_off, and exact ||f|_E||^2!
        # Wait: here f(m) = Lambda(m+2) - Lambda_M(m+2); on the n-th column, average Lambda_M(qn+2) ~ S(n)/log Q * log(q)?
        # To measure exact variance around S(n)*Q:
        #   R(n) = sum_{q in (Q, 2Q]} log(q) * Lambda(qn + 2)
        #   V_true = sum_{n} (R(n) - S(n) * Q)^2
        # For the exact diagonal of f_n(q) = Lambda(qn+2) - S(n)*Q / (sum_{q} log q):
        sum_logq = float(np.sum(log_qs))
        V_true = 0.0
        V_diag = 0.0
        V_main = 0.0
        norm_f_E_sq = 0.0
        R_list = []

        for idx, n in enumerate(ns):
            sn = S_ns[idx]
            vals = np.array([lam[q * n + 2] for q in qs], dtype=np.float64)
            Rn = float(np.dot(log_qs, vals))
            R_list.append(Rn)
            mean_n = sn * Q
            V_main += mean_n * mean_n
            V_true += (Rn - mean_n) ** 2
            # Local major-arc proxy on column n: c_n = mean_n / sum_logq
            cn = mean_n / sum_logq
            fn = vals - cn
            V_diag += float(np.sum((log_qs * fn) ** 2))
            norm_f_E_sq += float(np.sum(fn ** 2))

        V_off = V_true - V_diag
        # Full Bessel bound: Q2_norm * sum_{Y < m <= 4Y} lam[m+2]^2
        norm_lam_full_sq = float(np.sum(lam[Y + 2 : 4 * Y + 3] ** 2))
        bessel_full = Q2_norm * norm_lam_full_sq
        bessel_E = Q2_norm * norm_f_E_sq
        # Projection fraction: ||P_{Q,N} f||^2 / ||f|_E||^2 = (V_true / Q2_norm) / norm_f_E_sq = V_true / bessel_E
        proj_frac = V_true / bessel_E

        lines.append(
            f"  {alpha:5.2f} | {N:4d} | {Q:5d} | {V_main:11.1f} | {V_true:11.1f} | {V_diag:11.1f} | {V_off:+11.1f} | "
            f"{V_true/V_main:13.6f} | {bessel_full/V_main:15.2f} | {bessel_E/V_main:12.2f} | {proj_frac:.6f} (1/Q={1/Q:.6f})"
        )

    # [2] Check the ACTUAL structured linear sum L(t) = sum_{p0 in (N, 2N] prime} log(p0) p0^{it} (R(p0) - S(p0) Q)
    #     WITHOUT Cauchy-Schwarz, vs its target main term M(0) = sum_{p0} log(p0) S(p0) Q ~ Y!
    lines.append(f"\n[2] Exact Structured Linear Sum L(t) = sum_{{p0 ~ N prime}} log(p0) p0^(it) (R(p0) - S(p0) Q) at Y = {Y:,}:")
    lines.append("    (Target in prime_producing_sieves_2d Theorem 1.1/1.2: |L(t)| = o(M_0) where M_0 = sum log(p0) S(p0) Q ~ Y!)")
    for alpha in [0.25, 0.35, 0.45]:
        N = int(round(Y ** alpha))
        Q = Y // N
        qs = [q for q in range(Q + 1, 2 * Q + 1) if is_p[q]]
        log_qs = np.array([math.log(q) for q in qs], dtype=np.float64)
        p0s = [p for p in range(N + 1, 2 * N + 1) if is_p[p] and p > 2]
        diffs = []
        M0 = 0.0
        for p0 in p0s:
            sn = singular_series_n(p0, spf, C2)
            Rn = float(np.dot(log_qs, [lam[q * p0 + 2] for q in qs]))
            M0 += math.log(p0) * sn * Q
            diffs.append((p0, math.log(p0) * (Rn - sn * Q)))
        # Evaluate |L(t)| / M0 at t = 0, 1, 5, 20 and max over 50 random t in [-50, 50]
        ratios = []
        for t in [0.0, 1.0, 5.0, 20.0]:
            val = sum(w * (math.cos(t * math.log(p0)) + 1j * math.sin(t * math.log(p0))) for p0, w in diffs)
            ratios.append(f"t={t:4.1f}:{abs(val)/M0:.5f}")
        # Also compare with the Cauchy-Schwarz upper bound sqrt(N log N * V_true) / M0!
        V_p0 = sum((w / math.log(p0)) ** 2 for p0, w in diffs)
        cs_ratio = math.sqrt(sum(math.log(p0)**2 for p0 in p0s) * V_p0) / M0
        lines.append(f"    alpha={alpha:.2f} (N={N:4d}, Q={Q:5d}, #p0={len(p0s):3d}, M0={M0:10.1f}): "
                     + ", ".join(ratios) + f" | CS(V_true)/M0={cs_ratio:.5f}")

    # [3] CHECK THE EXACT SELBERG PARITY COUNTEREXAMPLE ON BOTH V(Y; N) AND L(t)!!
    #     Replace Lambda(m) by Lambda_fake(m) = Lambda(m) * (1 - lambda_Liouville(m))? No, on primes lambda(p) = -1!
    #     Better: replace Lambda(m) by 1_{Omega(m) = 2} * log(m) / (log log Y)?
    #     Wait: Selberg's exact parity witness on p = q*p0 + 2 replaces 1_{p prime} by 2 * 1_{p = r1*r2, P^-(p) > Y^{1/3}} / ln(2)
    #     on the SAME primes q, p0! Check directly: does the fake parity sequence match Type I (d <= Y^{1-eps})
    #     AND STILL FAIL L(0) (giving L_fake(0) = +M0 or -M0)??
    #     ACTUALLY EVEN SIMPLER: check the EXACT parity witness for R(n) itself (from prop:obstruction(c)):
    #     In the twin-free world where 1_P(qn+2) is replaced by (1 + lambda(qn+2)) on rough numbers:
    #       On PP (qn+2 prime): weight = 0!
    #       On PE (qn+2 = r1*r2): weight = 2!
    #     Check empirically at Y = 120,000, alpha = 0.35: how does S_2^{off}(Y; N) compare to V_main?!
    lines.append("\n[3] Direct check of S_2^{off}(Y; N) vs V_main at Y = 120,000:")
    for alpha in [0.25, 0.35, 0.45]:
        N = int(round(Y ** alpha))
        Q = Y // N
        qs = [q for q in range(Q + 1, 2 * Q + 1) if is_p[q]]
        log_qs = np.array([math.log(q) for q in qs], dtype=np.float64)
        ns = [n for n in range(N + 1, 2 * N + 1) if n % 2 == 1]
        S1 = 0.0
        S2 = 0.0
        S2_diag = 0.0
        Vm = 0.0
        for n in ns:
            sn = singular_series_n(n, spf, C2)
            vals = np.array([lam[q * n + 2] for q in qs], dtype=np.float64)
            Rn = float(np.dot(log_qs, vals))
            S1 += sn * Rn
            S2 += Rn * Rn
            S2_diag += float(np.sum((log_qs * vals) ** 2))
            Vm += (sn * Q) ** 2
        S2_off = S2 - S2_diag
        lines.append(f"    alpha={alpha:.2f}: S1/(Vm/Q)={S1/(Vm/Q):.5f} | S2_off/Vm={S2_off/Vm:.5f} | S2_diag/Vm={S2_diag/Vm:.5f} | (S2-2QS1+Vm)/Vm={(S2-2*Q*S1+Vm)/Vm:.5f}")

    out = "\n".join(lines) + "\n"
    p_out = pathlib.Path(pathlib.Path(__file__).with_name("verifica_suporte_vaughan_TQN_saida.txt"))
    p_out.write_text(out, encoding="utf-8")
    print(out)

if __name__ == "__main__":
    main()
