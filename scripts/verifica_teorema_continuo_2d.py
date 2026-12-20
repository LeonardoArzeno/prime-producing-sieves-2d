#!/usr/bin/env python3
"""verifica_teorema_continuo_2d.py -- Verificacao exata (19/12/2026):
  1. Confere que o nosso peso de crivo explicito em G1 bate com C- da PL de Q1b em todos os n (A2 e B2),
     e calcula o limite continuo exato 1 - I_2D(theta, L) por integracao numerica (dblquad).
  2. Testa o peso de crivo UNIVARIADO H-(X^2 - 1) diretamente nos INTEIROS REAIS X^2 - 1 (Y ate 2e5),
     verificando H-(X^2 - 1) = 1 nos gemeos e H-(X^2 - 1) <= 0 em TODOS os invisiveis nao gemeos,
     alem da decomposicao exata dos 3 termos da identidade de Ford-Maynard (main, Tipo I, Tipo II visivel).
"""
import math, time
from collections import Counter
import numpy as np
from scipy import integrate
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q1b_cota_inferior import dens1


def I_2D_continuo(theta, L):
    """Integral continua exata:
    iint_{2L <= a, b <= 1/2, a + b > 1 - 2*theta} da db / (a(1-a) b(1-b)).
    Valida para 1/6 < L < 1/4 e 0 <= theta <= L/2 (tal que parte lisa < theta e G1 contem (p|.))."""
    lo = 2.0 * L
    hi = 0.5
    cut = 1.0 - 2.0 * theta
    if cut >= 1.0:
        return 0.0
    def f(b, a):
        return 1.0 / (a * (1.0 - a) * b * (1.0 - b))
    def b_lo(a):
        return max(lo, cut - a)
    a_lo = max(lo, cut - hi)
    if a_lo >= hi:
        return 0.0
    val, err = integrate.dblquad(f, a_lo, hi, b_lo, lambda a: hi, epsabs=1e-13, epsrel=1e-13)
    return val


def deficit_discreto_exato(n, t, w, conv):
    """Soma exata de dens(p1, n-p1) * dens(q1, n-q1) sobre pares (p1, q1) com:
      t+w < p1 <= n//2,  t+w < q1 <= n//2,
      e p1 + q1 > n - t (estrito) ou p1 + q1 > n - t + 1 (frouxo).
    Atencao: quando p1 = n/2 (par), a particao (n/2, n/2) tem multiplicidade 2 -> fator 1/2!"""
    L = t + w
    lim = (n - t) if conv == 'estrito' else (n - t + 1)
    tot = 0.0
    cnt = 0
    for p1 in range(L + 1, n // 2 + 1):
        p2 = n - p1
        if p2 <= L: continue
        da = dens1((p2, p1), n)
        for q1 in range(L + 1, n // 2 + 1):
            q2 = n - q1
            if q2 <= L: continue
            if p1 + q1 > lim:
                db = dens1((q2, q1), n)
                tot += da * db
                cnt += 1
    return 1.0 - tot, cnt


def parte1_continuo():
    print("=" * 80)
    print("PARTE 1: FORMULA FECHADA DO DUAL EM G1 vs SAIDAS DE Q1b E LIMITE CONTINUO EXATO")
    print("=" * 80)
    # Confere contra os valores exatos de q1b_serie_exata_saida.txt
    ref_A2_est = {30: 0.941662, 40: 0.936841, 50: 0.933673, 60: 0.931445, 70: 0.929798, 80: 0.928531}
    ref_A2_fro = {30: 0.977698, 40: 0.967324, 50: 0.959731, 60: 0.954095, 70: 0.949786, 80: 0.946399}
    ref_B2_est = {30: 0.886874, 40: 0.874994, 50: 0.867566}
    ref_B2_fro = {30: 0.886874, 40: 0.874994, 50: 0.867566}

    lim_A2 = 1.0 - I_2D_continuo(0.05, 0.20)
    lim_B2 = 1.0 - I_2D_continuo(0.10, 0.20)
    print(f"\nSerie A2 (theta=0.05, L=0.20): LIMITE CONTINUO EXATO = {lim_A2:.10f}  (I_2D = {1-lim_A2:.10f})")
    for n in (30, 40, 50, 60, 70, 80, 200, 1000):
        t, w = n // 10, 2 * n // 5 - n // 10
        ve, ce = deficit_discreto_exato(n, t, w, 'estrito')
        vf, cf = deficit_discreto_exato(n, t, w, 'frouxo')
        de = f"{ve - ref_A2_est[n]:+.1e}" if n in ref_A2_est else "   n/a  "
        df = f"{vf - ref_A2_fro[n]:+.1e}" if n in ref_A2_fro else "   n/a  "
        print(f"  n={n:4d}: formula_est={ve:.6f} (diff_PL={de}, cnt={ce:5d})  "
              f"formula_fro={vf:.6f} (diff_PL={df}, cnt={cf:5d})  gap_to_lim=({ve-lim_A2:+.5f}, {vf-lim_A2:+.5f})")

    print(f"\nSerie B2 (theta=0.10, L=0.20): LIMITE CONTINUO EXATO = {lim_B2:.10f}  (1 - (ln 3/2)^2 = {1 - math.log(1.5)**2:.10f})")
    for n in (30, 40, 50, 200, 1000):
        t, w = n // 5, n // 5
        ve, ce = deficit_discreto_exato(n, t, w, 'estrito')
        vf, cf = deficit_discreto_exato(n, t, w, 'frouxo')
        de = f"{ve - ref_B2_est[n]:+.1e}" if n in ref_B2_est else "   n/a  "
        df = f"{vf - ref_B2_fro[n]:+.1e}" if n in ref_B2_fro else "   n/a  "
        print(f"  n={n:4d}: formula_est={ve:.6f} (diff_PL={de}, cnt={ce:5d})  "
              f"formula_fro={vf:.6f} (diff_PL={df}, cnt={cf:5d})  gap_to_lim=({ve-lim_B2:+.5f}, {vf-lim_B2:+.5f})")

    print("\nGrade do limite continuo exato C-_2D >= 1 - I_2D(theta, L) para 1/6 < L < 1/4, 0 <= theta <= L/2:")
    print(f"  {'L=th+nu':>8s}  {'theta':>6s}  {'nu':>6s}  {'I_2D':>10s}  {'1 - I_2D':>10s}")
    for L in (0.167, 0.175, 0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.24):
        for th in (0.01, 0.03, 0.05, 0.08, min(0.10, L/2)):
            if th > L / 2 + 1e-12: continue
            Ival = I_2D_continuo(th, L)
            print(f"  {L:8.3f}  {th:6.3f}  {L-th:6.3f}  {Ival:10.6f}  {1-Ival:10.6f}")


def parte2_inteiros_reais():
    print("\n" + "=" * 80)
    print("PARTE 2: TESTE DO PESO DE CRIVO UNIVARIADO H-(X^2 - 1) NOS INTEIROS REAIS")
    print("=" * 80)
    # Testa em X in (Y, 2Y] com X par (para que X-1, X+1 sejam impares, ou todos X com 6|X).
    # Nota: se X e par, X^2 - 1 e impar; se 6 | X, X^2 - 1 e coprimo com 6!
    # Mais geral: considere TODOS X in (Y, 2Y] com 6 | X (ou X par), e o peso UNIVARIADO H-(n) sobre n = X^2 - 1!
    # Parametros: x = (2Y)^2, theta = 0.05, L = 0.20 (ou theta = 0.08, L = 0.20 para ter varios primos < x^theta!).
    Y = 50000  # X in (50000, 100000], x = 10^10 -> x^0.08 = 6.31, x^0.10 = 10, x^0.20 = 100, x^0.25 = 316.2!
    x = float((2 * Y) ** 2)
    theta = 0.10
    L = 0.20
    # Nota: para X in (Y, 2Y], X^2 - 1 varia de Y^2 = x/4 a x.
    # Fixamos limiares de tamanho usando x:
    Z_th = x ** theta       # 10.0
    Z_L  = x ** L           # 100.0
    Z_q  = x ** 0.25        # 316.227...
    Z_pair = x ** (0.5 - theta)  # x^0.40 = 10000.0 -> d_big * d_small <= x^0.40 * x^0.10 = x^0.50 = 2Y!

    # Crivo de SPF ate 2*Y + 5 para fatorar X-1 e X+1 exatamente!
    Nmax = 2 * Y + 5
    spf = list(range(Nmax + 1))
    for i in range(2, int(Nmax ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, Nmax + 1, i):
                if spf[j] == j:
                    spf[j] = i

    def fatorar(m):
        res = []
        while m > 1:
            p = spf[m]
            res.append(p)
            m //= p
        return res

    def tem_divisor_em(facs, lo, hi):
        """Existe divisor d | prod(facs) com lo <= d <= hi? (Com multiplicidade exata!)"""
        divs = {1}
        for p in facs:
            novos = set()
            for d in divs:
                nd = d * p
                if nd <= hi:
                    if nd >= lo:
                        return True
                    novos.add(nd)
            divs |= novos
        return False

    def H_univariado(facs):
        """Calcula H-(n) = sum_{d | n} Lambda-_d exatamente, onde:
          Lambda-_d = g(d_big) * mu(d_small) * 1_{d_small <= Z_th},
          com d_small composto de primos < Z_th, d_big composto de primos > Z_L (e <= Z_q),
          g(1)=1, g(p)=-1 para Z_L < p <= Z_q, g(pq)=+1 para Z_L < p < q <= Z_q com pq <= Z_pair,
          (e g(p^2)=0). Nota: em n = prod p_i^{e_i}, sum_{d_s | n, d_s <= Z_th} mu(d_s) so depende dos primos distintos < Z_th."""
        primos_dist = sorted(set(facs))
        ps_small = [p for p in primos_dist if p < Z_th]
        ps_mid   = [p for p in primos_dist if Z_L < p <= Z_q]
        # Soma de Mobius truncada em Z_th sobre os primos distintos < Z_th:
        # (Em invisiveis com theta <= nu, prod(ps_small) < Z_th sempre, salvo potencias p^e!)
        # Calculamos EXATAMENTE sum_{S subset ps_small, prod(S) <= Z_th} (-1)^|S|
        subs = [(1, 1)]  # (prod, sign)
        for p in ps_small:
            novos = []
            for prod, sg in subs:
                np_ = prod * p
                if np_ <= Z_th:
                    novos.append((np_, -sg))
            subs.extend(novos)
        mu_sum = sum(sg for _, sg in subs)
        if mu_sum == 0:
            return 0
        # Soma de g sobre divisores livres de quadrados (ou todos com g(p^2)=0) de ps_mid:
        g_sum = 1  # d_big = 1
        for p in ps_mid:
            g_sum -= 1  # g(p) = -1
        for i in range(len(ps_mid)):
            for j in range(i + 1, len(ps_mid)):
                if ps_mid[i] * ps_mid[j] <= Z_pair:
                    g_sum += 1
        # Tambem checa se p^2 | n com p in ps_mid e p^2 <= Z_pair (nao incluimos g(p^2), entao g=0)
        return mu_sum * g_sum

    # Roda sobre X in (Y, 2Y] com X par (ou 6 | X -> sem 2 nem 3 em X^2-1!)
    # ATENCAO: se X e qualquer par, 3 | X^2 - 1 para 2/3 dos X, e 3 < Z_th = 10 -> mu_sum = 0!
    # E se X e impar, 4 | X^2 - 1 e 2 < Z_th -> mu_sum = 0!
    # Testamos TODOS os inteiros X in (Y, 2Y] (sem sequer restringir a 6|X)!
    t0 = time.time()
    n_gemeos = 0
    sum_H_gemeos = 0
    n_inv_naogem = 0
    violacoes_inv = []
    sum_H_inv_naogem = 0
    sum_H_vis = 0
    sum_H_total = 0
    inv_neg_tipos = Counter()

    for X in range(Y + 1, 2 * Y + 1):
        fu = fatorar(X - 1)
        fv = fatorar(X + 1)
        facs = fu + fv
        eh_gem = (len(fu) == 1 and len(fv) == 1)
        eh_vis = tem_divisor_em(facs, Z_th, Z_L)
        Hval = H_univariado(facs)
        sum_H_total += Hval
        if eh_gem:
            n_gemeos += 1
            sum_H_gemeos += Hval
            if eh_vis or Hval != 1:
                violacoes_inv.append(('GEMEO', X, fu, fv, eh_vis, Hval))
        elif not eh_vis:
            n_inv_naogem += 1
            sum_H_inv_naogem += Hval
            if Hval > 0:
                violacoes_inv.append(('INV_POS', X, fu, fv, eh_vis, Hval))
            elif Hval < 0:
                inv_neg_tipos[(len(fu), len(fv), Hval)] += 1
        else:
            sum_H_vis += Hval

    # Cota inferior obtida pelos termos reais: sum_H_inv = sum_H_gemeos + sum_H_inv_naogem
    sum_H_inv = sum_H_gemeos + sum_H_inv_naogem
    print(f"Y={Y} (X in ({Y}, {2*Y}], x={x:.1e}, Z_th={Z_th:.2f}, Z_L={Z_L:.2f}, Z_q={Z_q:.2f}, Z_pair={Z_pair:.1f}) [{time.time()-t0:.2f}s]")
    print(f"  Gemeos reais:          {n_gemeos}  (sum H- nos gemeos = {sum_H_gemeos})")
    print(f"  Invisiveis nao gemeos: {n_inv_naogem}  (sum H- = {sum_H_inv_naogem}, tipos com H-<0: {dict(inv_neg_tipos)})")
    print(f"  VIOLACOES (gemeo!=1 ou invisivel>0): {len(violacoes_inv)}")
    if violacoes_inv:
        for v in violacoes_inv[:10]:
            print("    VIOLACAO:", v)
    print(f"  Razao (sum H- nos invisiveis) / n_gemeos = {sum_H_inv / n_gemeos:.6f}  (teorico 1 - I_2D(0.10, 0.20) = {1 - I_2D_continuo(0.10, 0.20):.6f})")
    print(f"  Decomposicao exata: sum_H_total (Tipo I) = {sum_H_total},  sum_H_vis (Tipo II) = {sum_H_vis},  diff = {sum_H_total - sum_H_vis} (= sum_H_inv = {sum_H_inv})")


if __name__ == '__main__':
    parte1_continuo()
    parte2_inteiros_reais()
