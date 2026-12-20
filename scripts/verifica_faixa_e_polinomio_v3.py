"""
Reproducible numerical verification for the diagonal-band comparison sequence b_{u,v}
(Section 1.3) and the explicit degree-2 shifted-divisor main-term polynomial P_{d1,d2}
(Proposition 2.5) of:

  L. Arzeno, "Optimal Two-Dimensional Prime-Producing Sieves on Balanced Products:
  Exact Continuum Constants, Univariate Collapse, and Shifted Divisor Convolutions".

Verifies:
  1. On B_{H0}(2000, 0.5) with H0 = 100: total mass sum b / sum a, archimedean
     half-interval fraction uv <= Y^2(1 + delta/2) (comparing diagonal band vs.
     unbanded square), prime-pair count, and shifted-divisor sum (D_theta) at D = 10.
  2. At T = 200,000: exact integral 2 * int_1^T P_{d1,d2}(log t) dt from eq. (2.6)-(2.7)
     against sum_{u <= T, 2 nmid u, d1|u, d2|u+2} tau(u) tau(u+2) across
     (d1, d2) in {(1,1), (3,1), (1,3), (5,1), (3,5)}.
"""

import math
from math import gcd


def prime_sieve(limit: int):
    is_p = bytearray(b"\x01") * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, int(limit**0.5) + 1):
        if is_p[i]:
            is_p[i * i : limit + 1 : i] = bytearray(len(range(i * i, limit + 1, i)))
    return is_p, [p for p in range(2, limit + 1) if is_p[p]]


def divisor_counts(limit: int):
    tau = [0] * (limit + 1)
    for d in range(1, limit + 1):
        for m in range(d, limit + 1, d):
            tau[m] += 1
    return tau


def mobius_sieve(limit: int):
    mu = [1] * (limit + 1)
    mu[0] = 0
    is_p, primes = prime_sieve(limit)
    for p in primes:
        for m in range(p, limit + 1, p):
            mu[m] = -mu[m]
        p2 = p * p
        for m in range(p2, limit + 1, p2):
            mu[m] = 0
    return mu


def verify_diagonal_band():
    print("=" * 72)
    print("PART 1: DIAGONAL-BAND COMPARISON SEQUENCE b_{u,v} ON B_{H0}(2000, 0.5)")
    print("=" * 72)
    Y = 2000
    delta = 0.5
    U_max = int((1.0 + delta) * Y)
    H0 = 100
    V_max = U_max + H0 + 2

    is_p, primes = prime_sieve(V_max)
    tau = divisor_counts(V_max)
    mu = mobius_sieve(20)

    # Twin-prime constant C2 = prod_{p > 2} (1 - 1/(p-1)^2)
    _, primes_c2 = prime_sieve(50000)
    C2 = 1.0
    for p in primes_c2:
        if p > 2:
            C2 *= 1.0 - 1.0 / ((p - 1) ** 2)

    # Multiplicative factor prod_{p|m, p>2} (p-1)/(p-2) for odd m
    w_side = [1.0] * (V_max + 1)
    for p in primes:
        if p > 2:
            fac = (p - 1.0) / (p - 2.0)
            for m in range(p, V_max + 1, p):
                w_side[m] *= fac

    # Reference sequence a_{u,v} = 1_{v = u + 2, 2 nmid u} for Y < u <= (1+delta)Y
    half_cut = (Y * Y) * (1.0 + delta / 2.0)
    D = 10

    a_mass = 0
    a_half = 0
    a_twins = 0
    a_D = 0.0

    for u in range(Y + 1, U_max + 1):
        if u % 2 == 0:
            continue
        v = u + 2
        a_mass += 1
        if u * v <= half_cut:
            a_half += 1
        if is_p[u] and is_p[v]:
            a_twins += 1
        tuv = tau[u] * tau[v]
        uv = u * v
        for d in range(1, D + 1):
            if mu[d] != 0 and uv % d == 0:
                a_D += mu[d] * tuv

    # Diagonal-band comparison sequence b_{u,v} = (1/H0) * w(u,v) * 1_{2 nmid uv, |v-u|<=H0}
    b_mass = 0.0
    b_half = 0.0
    b_twins = 0.0
    b_D = 0.0

    for u in range(Y + 1, U_max + 1):
        if u % 2 == 0:
            continue
        wu = w_side[u]
        tu = tau[u]
        pu = is_p[u]
        v_lo = u - H0
        if v_lo % 2 == 0:
            v_lo += 1
        v_hi = u + H0
        for v in range(v_lo, v_hi + 1, 2):
            if gcd(u, v) != 1:
                continue
            b_uv = (C2 / H0) * wu * w_side[v]
            b_mass += b_uv
            if u * v <= half_cut:
                b_half += b_uv
            if pu and is_p[v]:
                b_twins += b_uv
            tuv = tu * tau[v]
            uv = u * v
            for d in range(1, D + 1):
                if mu[d] != 0 and uv % d == 0:
                    b_D += mu[d] * b_uv * tuv

    # Unbanded square control on (Y, (1+delta)Y]^2 for comparison
    sq_mass = 0.0
    sq_half = 0.0
    for u in range(Y + 1, U_max + 1):
        if u % 2 == 0:
            continue
        wu = w_side[u]
        for v in range(Y + 1, U_max + 1):
            if v % 2 == 0 or gcd(u, v) != 1:
                continue
            b_sq = (2.0 / (delta * Y)) * C2 * wu * w_side[v]
            sq_mass += b_sq
            if u * v <= half_cut:
                sq_half += b_sq

    print(f"C2 (p <= 50000)         = {C2:.10f}")
    print(f"Total mass              : a = {a_mass}, b_band = {b_mass:.4f}, ratio b/a = {b_mass/a_mass:.6f}")
    print(f"Half-interval fraction  : a = {a_half/a_mass:.5f}, b_band = {b_half/b_mass:.5f} (square control = {sq_half/sq_mass:.5f})")
    print(f"Prime pairs             : a = {a_twins}, b_band = {b_twins:.2f}")
    print(f"(D_theta) at D = {D:2d}     : a = {a_D:.1f}, b_band = {b_D:.1f}, ratio b/a = {b_D/a_D:.4f}")


def verify_polynomial_main_term():
    print("\n" + "=" * 72)
    print("PART 2: EXPLICIT POLYNOMIAL 2 * int_1^T P_{d1,d2}(log t) dt AT T = 200,000")
    print("=" * 72)
    T = 200000
    tau = divisor_counts(T + 2)
    _, primes = prime_sieve(10000)
    odd_primes = [p for p in primes if p > 2]
    gamma = 0.5772156649015329

    def F_euler(s1: float, s2: float, d1: int, d2: int) -> float:
        val = ((1.0 - 2.0 ** (-s1)) ** 2) * ((1.0 - 2.0 ** (-s2)) ** 2)
        for p in odd_primes:
            q1 = (1.0 - p ** (-s1)) ** 2
            q2 = (1.0 - p ** (-s2)) ** 2
            inv_1mp = 1.0 / (1.0 - 1.0 / p)
            if d1 % p == 0:
                bp = q2 * (1.0 - q1) * inv_1mp
            elif d2 % p == 0:
                bp = q1 * (1.0 - q2) * inv_1mp
            else:
                bp = q1 * q2 * ((1.0 - 2.0 / p) * (inv_1mp ** 2) + inv_1mp * (1.0 / q1 + 1.0 / q2 - 2.0))
            val *= bp
        return val

    eps = 1e-5
    steps = 2000
    h = (T - 1.0) / steps
    print(f"{'(d1,d2)':<8} {'F(1,1)':>10} {'exact_F':>10} {'2*int_P':>12} {'actual_sum':>12} {'ratio':>10}")
    for d1, d2 in [(1, 1), (3, 1), (1, 3), (5, 1), (3, 5)]:
        F0 = F_euler(1.0, 1.0, d1, d2)
        F1 = (F_euler(1.0 + eps, 1.0, d1, d2) - F_euler(1.0 - eps, 1.0, d1, d2)) / (2.0 * eps)
        F2 = (F_euler(1.0, 1.0 + eps, d1, d2) - F_euler(1.0, 1.0 - eps, d1, d2)) / (2.0 * eps)
        F12 = (
            F_euler(1.0 + eps, 1.0 + eps, d1, d2)
            - F_euler(1.0 + eps, 1.0 - eps, d1, d2)
            - F_euler(1.0 - eps, 1.0 + eps, d1, d2)
            + F_euler(1.0 - eps, 1.0 - eps, d1, d2)
        ) / (4.0 * eps * eps)

        def P(L: float) -> float:
            z = L + 2.0 * gamma
            return F12 + z * (F1 + F2) + (z * z) * F0

        int_P = sum(P(math.log(1.0 + (i + 0.5) * h)) for i in range(steps)) * h
        pred = 2.0 * int_P
        actual = sum(tau[u] * tau[u + 2] for u in range(1, T + 1, 2) if u % d1 == 0 and (u + 2) % d2 == 0)

        # Closed-form leading coefficient: (1/(2*pi^2)) * prod_{p|d1*d2} (2p-1)/(p(p+1))
        exact_F = 1.0 / (2.0 * math.pi * math.pi)
        for p in odd_primes:
            if (d1 * d2) % p == 0:
                exact_F *= (2 * p - 1) / (p * (p + 1))

        print(f"({d1},{d2})    {F0:10.6f} {exact_F:10.6f} {pred:12.1f} {actual:12d} {actual/pred:10.5f}")


if __name__ == "__main__":
    verify_diagonal_band()
    verify_polynomial_main_term()
