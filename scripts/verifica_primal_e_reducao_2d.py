#!/usr/bin/env python3
"""verifica_primal_e_reducao_2d.py -- Verificacao completa (19/12/2026) dos itens (i) e (ii) do Artigo 1:
  (i) Construcao primal continua com peso exponencial chi(s) = (1 - e^{-s}) * 1_{s >= eta0}:
      - Confere a formula geradora de Linnik L_b(x1, xi) e L_b(a, x1, xi) contra a definicao (5.1) de Ford-Maynard.
      - Confere omega_chi(u) -> 1, rho_chi(t) -> e^{-t}, Phi_chi(v) <= 1 (sem overshoot na Classe 1b!),
        e F_chi(u; ta) = 0 em (0, ta), e^{-ta} em u >= ta (Classe 2 e faixa x1 in (b-W, b)).
      - Confere convergencia da cota superior primal 1 + f(1; 1) -> 1 - I_2D(theta, L) quando delta0 -> 0.
  (ii) Reducao analitica Perron/Buchstab dos visiveis (para H_3 e H_tau em intervalo curto):
      - Confere a particao exata visivel <=> Caso A (n1 >= Z_th) XOR Caso B (n1 < Z_th e n2 visivel).
      - Confere que no Caso B mu_{<= Z_th}(n1) == 1_{n1 = 1} identicamente.
      - Confere a identidade exata de fatoracao para Caso A de H_tau:
          mu_{<= Z}(n1) * tau(n1) = sum_{n1 = e^2 u' v', e u' <= Z, gcd(e, u')=1} mu(e)^2 mu(u') tau(u') tau(v').
      - Confere o peso ESTRITAMENTE UNIVARIADO H_tau^{univ}(X^2 - 1) no intervalo curto X in (Y, (1+delta)Y].
"""
import math, itertools
from collections import Counter
import numpy as np
from scipy import integrate


def L_linnik_x1(t, s_list):
    k = len(s_list)
    tot = 0
    for r in range(k + 1):
        for comb in itertools.combinations(range(k), r):
            if sum(s_list[i] for i in comb) < t:
                tot += (-1) ** (k - r)
    return tot


def L_def51_x1(t, s_list):
    items = list(range(len(s_list) + 1))
    def cnt_ord(rem, j):
        if j == 1:
            return (1 if sum(s_list[i - 1] for i in rem if i != 0) < t else 0) if 0 in rem else 1
        c = 0
        for r in range(1, len(rem) - (j - 1) + 1):
            for B in itertools.combinations(rem, r):
                if 0 in B and sum(s_list[i - 1] for i in B if i != 0) >= t:
                    continue
                c += cnt_ord([x for x in rem if x not in B], j - 1)
        return c
    return sum(((-1) ** (j + 1) / j) * cnt_ord(items, j) for j in range(1, len(items) + 1))


def L_class2_formula(t_a, t_x, s_list):
    k = len(s_list)
    a_coef, b_coef = {}, {}
    for mask in range(1 << k):
        u_len = bin(mask).count('1')
        sa = sb = 0
        sub = mask
        while True:
            s_sum = sum(s_list[i] for i in range(k) if (sub >> i) & 1)
            sgn = (-1) ** (u_len - bin(sub).count('1'))
            if s_sum < t_a: sa += sgn
            if s_sum < t_x: sb += sgn
            if sub == 0: break
            sub = (sub - 1) & mask
        a_coef[mask] = sa
        b_coef[mask] = sb
    full = (1 << k) - 1
    return sum(-a_coef[m] * b_coef[full ^ m] for m in range(1 << k))


def L_class2_def51(t_a, t_x, s_list):
    items = list(range(len(s_list) + 2))
    def ok(B):
        if 0 in B and 1 in B: return False
        if 0 in B: return sum(s_list[i - 2] for i in B if i >= 2) < t_a
        if 1 in B: return sum(s_list[i - 2] for i in B if i >= 2) < t_x
        return True
    def cnt_ord(rem, j):
        if j == 1: return 1 if ok(rem) else 0
        c = 0
        for r in range(1, len(rem) - (j - 1) + 1):
            for B in itertools.combinations(rem, r):
                if not ok(B): continue
                c += cnt_ord([x for x in rem if x not in B], j - 1)
        return c
    return sum(((-1) ** (j + 1) / j) * cnt_ord(items, j) for j in range(1, len(items) + 1))


def I_2D_exact(theta, L):
    lo, hi, cut = 2.0 * L, 0.5, 1.0 - 2.0 * theta
    val, _ = integrate.dblquad(
        lambda b, a: 1.0 / (a * (1.0 - a) * b * (1.0 - b)),
        max(lo, cut - hi), hi,
        lambda a: max(lo, cut - a), lambda a: hi,
        epsabs=1e-12, epsrel=1e-12,
    )
    return val


def I_2D_shrunk(theta, L, d0):
    lo, hi, cut = 2.0 * L + d0, 0.5 - d0, 1.0 - 2.0 * theta + 2.0 * d0
    if lo + d0 >= hi:
        return 0.0
    def inner(b):
        a_lo = max(lo, cut - b)
        a_hi = b - d0
        if a_lo >= a_hi:
            return 0.0
        v, _ = integrate.quad(lambda a: 1.0 / (a * (1.0 - a) * b * (1.0 - b)), a_lo, a_hi, epsabs=1e-11, epsrel=1e-11)
        return 2.0 * v
    val, _ = integrate.quad(inner, max(lo + d0, cut - (hi - d0)), hi, epsabs=1e-11, epsrel=1e-11)
    return val


def parte1_primal():
    print("=" * 80)
    print("PARTE (i): CONSTRUCAO PRIMAL CONTINUA COM chi(s) = (1 - e^{-s}) * 1_{s >= eta0}")
    print("=" * 80)
    e1 = max(abs(L_linnik_x1(t, sl) - L_def51_x1(t, sl))
             for t, sl in [(0.5, [1.2, 1.5]), (1.5, [1.2, 1.5]), (2.5, [1.2, 1.5, 1.1]), (3.0, [1.1, 1.2, 1.3])])
    e2 = max(abs(L_class2_formula(ta, tx, sl) - L_class2_def51(ta, tx, sl))
             for ta, tx, sl in [(0.5, 0.5, [1.2, 1.5]), (2.5, 0.5, [1.2, 1.5]),
                                (2.5, 1.5, [1.1, 1.2, 1.3]), (5.0, 0.5, [1.2, 1.5, 1.1])])
    print(f"Check funcoes geradoras de Linnik vs Def.(5.1) FM: err(L_b(x1,xi))={e1:.1e}, err(L_b(a,x1,xi))={e2:.1e}")
    assert e1 < 1e-12 and e2 < 1e-12

    T_max = 12.0; N = 6000; dt = T_max / N; u = np.linspace(0, T_max, N + 1)
    for eta0 in (0.0, 0.01):
        chi = np.where(u >= eta0, 1.0 - np.exp(-u), 0.0)
        om = np.zeros(N + 1); rp = np.zeros(N + 1); rh = np.ones(N + 1)
        for i in range(1, N + 1):
            integ_om = dt * (0.5 * chi[i] * om[0] + np.dot(chi[1:i][::-1], om[1:i])) if i > 1 else 0.0
            om[i] = (chi[i] + integ_om) / u[i]
            integ_rp = dt * (0.5 * chi[i] * rp[0] + np.dot(chi[1:i][::-1], rp[1:i])) if i > 1 else 0.0
            rp[i] = (-chi[i] - integ_rp) / u[i]
            rh[i] = rh[i - 1] + 0.5 * dt * (rp[i - 1] + rp[i])
        Nt = int(round(8.0 / dt))
        phis = [float(np.trapezoid(rh[:Nt+1] * om[int(round(v/dt)):int(round(v/dt))+Nt+1], u[:Nt+1]))
                for v in np.linspace(0.0, 4.0, 81)]
        it = int(round(4.0 / dt))
        fvals = {}
        for uv in (1.0, 3.0, 5.0, 8.0):
            iu = int(round(uv / dt)); lim = min(iu, it)
            w_idx = np.arange(0, lim + 1)
            fvals[uv] = om[iu] + float(np.trapezoid(rp[w_idx] * om[iu - w_idx], u[w_idx])) + (rp[iu] if iu < it else 0.0)
        print(f"eta0={eta0:.2f}: max|om-1|={np.max(np.abs(om[int(0.2/dt):]-1)):.5f}, "
              f"max|rho-e^-t|={np.max(np.abs(rh-np.exp(-u))):.5f}, Phi(v) in [{min(phis):.5f}, {max(phis):.5f}]")
        print(f"         F_chi(u;4): u=1:{fvals[1.0]:+.5f}, u=3:{fvals[3.0]:+.5f} (alvo 0) | "
              f"u=5:{fvals[5.0]:+.5f}, u=8:{fvals[8.0]:+.5f} (alvo e^-4={math.exp(-4):.5f})")

    print("\nConvergencia da cota primal C-_2D <= 1 - (1 - 4*delta0)*I_shrunk(delta0) -> 1 - I_2D:")
    for name, th, L in [("A2 (0.05, 0.20)", 0.05, 0.20), ("B2 (0.10, 0.20)", 0.10, 0.20), ("C  (0.08, 0.17)", 0.08, 0.17)]:
        ex = I_2D_exact(th, L)
        gaps = []
        for d0 in (0.01, 0.003, 0.001, 0.0002):
            ub = 1.0 - (1.0 - 4.0 * d0) * I_2D_shrunk(th, L, d0)
            gaps.append(f"d0={d0:.4f}:{ub:.6f}({ub-(1-ex):+.5f})")
        print(f"  {name} [1-I_2D={1-ex:.6f}]: " + " | ".join(gaps))


def parte2_reducao_visiveis():
    print("\n" + "=" * 80)
    print("PARTE (ii): REDUCAO PERRON/BUCHSTAB DOS VISIVEIS (H_3 E H_tau EM INTERVALO CURTO)")
    print("=" * 80)
    Nmax = 220000
    spf = list(range(Nmax + 1))
    for i in range(2, int(Nmax ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, Nmax + 1, i):
                if spf[j] == j:
                    spf[j] = i

    def mu(n):
        c = 0
        while n > 1:
            p = spf[n]; n //= p
            if n % p == 0: return 0
            c += 1
        return -1 if c % 2 else 1

    def tau(n):
        t = 1
        while n > 1:
            p = spf[n]; e = 0
            while n % p == 0: n //= p; e += 1
            t *= (e + 1)
        return t

    def fatorar(m):
        res = []
        while m > 1:
            p = spf[m]; res.append(p); m //= p
        return res

    def tem_div(facs, lo, hi):
        divs = {1}
        for p in facs:
            novos = set()
            for d in divs:
                nd = d * p
                if nd <= hi:
                    if nd >= lo: return True
                    novos.add(nd)
            divs |= novos
        return False

    # 1. Identidade Caso A para mu_{<=Z}(n1)*tau(n1):
    errs_id = 0
    Z_test = 15
    for n1 in range(1, 1500):
        lhs = sum(mu(d) for d in range(1, min(n1, Z_test) + 1) if n1 % d == 0) * tau(n1)
        rhs = 0
        for e in range(1, math.isqrt(n1) + 1):
            me = mu(e)
            if me == 0 or n1 % (e * e) != 0: continue
            rem = n1 // (e * e)
            for up in range(1, min(rem, Z_test // e) + 1):
                if rem % up == 0 and math.gcd(e, up) == 1:
                    mup = mu(up)
                    if mup != 0:
                        rhs += (me * me) * mup * tau(up) * tau(rem // up)
        if lhs != rhs:
            errs_id += 1
    print(f"1) Identidade Caso A mu_{{<=Z}}(n1)*tau(n1) [n1 < 1500, Z={Z_test}]: erros = {errs_id}")
    assert errs_id == 0

    # 2. Particao Caso A / Caso B + teste de H_tau ESTRITAMENTE UNIVARIADO em intervalo curto:
    Y = 100000; delta = 0.05; x = float(Y * Y); sqrtY = math.sqrt(Y)
    for th, L in [(0.10, 0.20), (0.05, 0.20), (0.08, 0.17)]:
        Z_th, Z_L = x ** th, x ** L
        err_part = err_B = 0
        cA = cB_gt1 = cB_1 = twins = inv_sf = inv_sf_0 = inv_band = inv_sq = 0
        sum_tw = 0.0
        for X in range(Y + 1, int(Y * (1.0 + delta)) + 1):
            if X % 2 != 0: continue
            fu, fv = fatorar(X - 1), fatorar(X + 1)
            facs = fu + fv
            f1 = [p for p in facs if p < Z_th]
            f2 = [p for p in facs if p >= Z_th]
            n1 = 1
            for p in f1: n1 *= p
            vis = tem_div(facs, Z_th, Z_L)
            isA = (n1 >= Z_th)
            isB = (not isA) and tem_div(f2, Z_th, Z_L)
            if vis != (isA or isB): err_part += 1
            subs = [(1, 1)]
            for p in sorted(set(f1)):
                subs.extend([(prod * p, -sg) for prod, sg in subs if prod * p <= Z_th])
            ms = sum(sg for _, sg in subs)
            if isA:
                cA += 1
            elif isB:
                if n1 > 1:
                    cB_gt1 += 1
                    if ms != 0: err_B += 1
                else:
                    cB_1 += 1
            else:
                if ms == 0: continue
                cu, cv = Counter(fu), Counter(fv)
                tn = 1
                for e in cu.values(): tn *= (e + 1)
                for e in cv.values(): tn *= (e + 1)
                cmid = sum(1 for p in set(facs) if Z_L < p <= sqrtY)
                Hu = ms * (0.25 * tn - 2.0 * cmid)
                if len(fu) == 1 and len(fv) == 1:
                    twins += 1; sum_tw += Hu
                elif len(facs) == len(set(facs)):
                    inv_sf += 1
                    if abs(Hu) < 1e-12: inv_sf_0 += 1
                    else: inv_band += 1
                else:
                    inv_sq += 1
        print(f"2) (th={th:.2f}, L={L:.2f}) Y={Y}, delta={delta}: err_part={err_part}, err_CasoB_mu={err_B} | "
              f"A={cA}, B(n1>1)={cB_gt1}, B(n1=1)={cB_1} | "
              f"gemeos={twins}(sum={sum_tw:.0f}), inv_SF={inv_sf}(zero={inv_sf_0},banda={inv_band}), inv_sq={inv_sq}")
        assert err_part == 0 and err_B == 0


if __name__ == "__main__":
    parte1_primal()
    parte2_reducao_visiveis()
