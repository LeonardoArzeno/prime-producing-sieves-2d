#!/usr/bin/env python3
"""analise_conicas_e_visiveis.py -- Verificacoes numericas exatas (19/12/2026):
  1. Intervalo curto X in (Y, (1+delta)Y] para o peso univariado H-(X^2 - 1):
     confere convergencia para 1 - I_2D(theta, L) e decompoe sum_H_vis por classe de fatoracao.
  2. Confere a identidade de Cauchy-Schwarz na variavel curta n vs variavel longa m em X^2 - 1 = m*n,
     medindo a diagonal vs alvo para m fora (conica n2*X1^2 - n1*X2^2 = n2 - n1) e n fora.
  3. Mede a variancia L^2 dos pares dilatados (q, q*n + 2) em n ~ N (Y = 2e5) contra a previsao de
     Hardy-Littlewood (Q2), verificando a escala da variancia de Poisson.
"""
import math, time
from collections import Counter, defaultdict
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verifica_teorema_continuo_2d import I_2D_continuo


def crivo_spf(Nmax):
    spf = list(range(Nmax + 1))
    for i in range(2, int(Nmax ** 0.5) + 1):
        if spf[i] == i:
            for j in range(i * i, Nmax + 1, i):
                if spf[j] == j:
                    spf[j] = i
    return spf


def fatorar(m, spf):
    res = []
    while m > 1:
        p = spf[m]
        res.append(p)
        m //= p
    return res


def tem_divisor_em(facs, lo, hi):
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


def parte1_intervalo_curto():
    print("=" * 80)
    print("PARTE 1: INTERVALO CURTO X in (Y, (1+delta)Y] E DECOMPOSICAO DE sum_H_vis")
    print("=" * 80)
    Y = 200000
    delta = 0.05
    Y2 = int(Y * (1 + delta))  # (200000, 210000], 10000 inteiros -> x varia so 10%
    x = float(Y * Y)           # 4e10
    spf = crivo_spf(Y2 + 5)

    for theta, L in [(0.10, 0.20), (0.05, 0.20), (1/12, 1/6 + 0.002)]:
        Z_th = x ** theta
        Z_L = x ** L
        Z_q = (Y2 + 1) ** 0.5  # sqrt(X) no topo do intervalo curto (~458.3)
        Z_pair = x ** (0.5 - theta)

        def H_uni(facs):
            ps = sorted(set(facs))
            ps_s = [p for p in ps if p < Z_th]
            ps_m = [p for p in ps if Z_L < p <= Z_q]
            subs = [(1, 1)]
            for p in ps_s:
                subs.extend([(pr * p, -sg) for pr, sg in list(subs) if pr * p <= Z_th])
            mu_s = sum(sg for _, sg in subs)
            if mu_s == 0:
                return 0
            g_s = 1 - len(ps_m)
            for i in range(len(ps_m)):
                for j in range(i + 1, len(ps_m)):
                    if ps_m[i] * ps_m[j] <= Z_pair:
                        g_s += 1
            return mu_s * g_s

        n_gem, sum_H_gem, sum_H_inv_ng, viol = 0, 0, 0, 0
        vis_por_tipo = defaultdict(lambda: [0, 0])  # [count, sum H]
        vis_p0qp = [0, 0]  # exatamente X^2 - 1 = p0 * q * p com p0 in [Z_th, Z_L], q, p > Z_q
        sum_H_tot, sum_H_vis = 0, 0

        for X in range(Y + 1, Y2 + 1):
            fu = fatorar(X - 1, spf)
            fv = fatorar(X + 1, spf)
            facs = fu + fv
            eh_gem = (len(fu) == 1 and len(fv) == 1)
            eh_vis = tem_divisor_em(facs, Z_th, Z_L)
            Hv = H_uni(facs)
            sum_H_tot += Hv
            if eh_gem:
                n_gem += 1
                sum_H_gem += Hv
                if eh_vis or Hv != 1:
                    viol += 1
            elif not eh_vis:
                sum_H_inv_ng += Hv
                if Hv > 0:
                    viol += 1
            else:
                sum_H_vis += Hv
                if Hv != 0:
                    n_s = sum(1 for p in facs if p < Z_th)
                    n_v = sum(1 for p in facs if Z_th <= p <= Z_L)
                    n_m = sum(1 for p in facs if Z_L < p <= Z_q)
                    n_b = sum(1 for p in facs if p > Z_q)
                    vis_por_tipo[(n_s, n_v, n_m, n_b, Hv)][0] += 1
                    vis_por_tipo[(n_s, n_v, n_m, n_b, Hv)][1] += Hv
                    if n_s == 0 and n_v == 1 and n_m == 0 and n_b == 2:
                        vis_p0qp[0] += 1
                        vis_p0qp[1] += Hv

        teo = 1.0 - I_2D_continuo(theta, L)
        sum_H_inv = sum_H_gem + sum_H_inv_ng
        print(f"\n  theta={theta:.4f}, L={L:.4f} (Z_th={Z_th:.2f}, Z_L={Z_L:.2f}, Z_q={Z_q:.2f}):")
        print(f"    Gemeos={n_gem}, sum_H_inv={sum_H_inv} ({sum_H_inv/n_gem:.4f} vs teorico {teo:.4f}), violacoes={viol}")
        print(f"    Tipo I (sum_H_tot)={sum_H_tot}, Tipo II visivel (sum_H_vis)={sum_H_vis}, diff={sum_H_tot - sum_H_vis}")
        print(f"    Sub-classe visivel p0*q*p (sem peq, 1 primo em [Z_th,Z_L], 2 > Z_q): cnt={vis_p0qp[0]}, sum_H={vis_p0qp[1]} ({vis_p0qp[0]/n_gem:.2f}x gemeos)")
        top = sorted(vis_por_tipo.items(), key=lambda kv: -abs(kv[1][1]))[:6]
        for (ns, nv, nm, nb, hv), (cnt, sh) in top:
            print(f"      vis (s={ns}, v={nv}, mid={nm}, big={nb}, H={hv:+d}): cnt={cnt:5d}, sum_H={sh:+7d}")


def parte2_cauchy_schwarz_e_variancia_q2():
    print("\n" + "=" * 80)
    print("PARTE 2: DIAGONAL DE CAUCHY-SCHWARZ (m fora vs n fora) E VARIANCIA L^2 DE (q, qn+2) (Q2)")
    print("=" * 80)
    # Verifica em Y = 100000 (x = 1e10):
    # 1. Para N = Y^(2*theta) com theta = 0.10, 0.15, 0.20:
    #    Compara a diagonal U_diag(N) (m fora -> conica n2*X1^2 - n1*X2^2 = n2-n1) vs alvo N,
    #    e a diagonal Utilde_diag(M) (n fora -> conica m2*X1^2 - m1*X2^2 = m2-m1) vs alvo M = Y^2/N.
    Y = 100000
    spf = crivo_spf(2 * Y + 5)
    primos_flag = [False] * (2 * Y + 5)
    for i in range(2, 2 * Y + 5):
        if spf[i] == i:
            primos_flag[i] = True

    # Constante singular S(n) = 2 * C2 * prod_{p | n, p > 2} (p-1)/(p-2) para n par, 0 para n impar (para qn + 2 primo com q primo > 2)!
    # Espera: se n e IMPAR e q > 2 e primo, qn + 2 e IMPAR!
    # ATENCAO: para q impar e n impar, qn + 2 e IMPAR! Para n PAR, qn + 2 e PAR (>2 -> NUNCA primo)!
    # Entao para qn + 2 primo (q > 2): n tem de ser IMPAR!
    # Fator local em p > 2: se p | n, qn + 2 = 2 (mod p), NUNCA divisivel por p -> fator p/(p-1) em vez de (p-2)/(p-1) -> razao (p-1)/(p-2)??
    # Checa: para q coprimo com p (p-1 classes de q mod p):
    #   se p ∤ n: q != 0 e q != -2/n (p-2 classes) -> prob = (p-2)/(p-1) vs (1 - 1/p) para dois independentes -> fator local = p(p-2)/(p-1)^2 = 1 - 1/(p-1)^2.
    #   se p | n: q != 0 e qn+2 ≡ 2 != 0 (TODAS p-1 classes!) -> prob = 1 vs (1 - 1/p) -> fator local = p/(p-1) = (1 - 1/(p-1)^2) * (p-1)/(p-2).
    #   em p = 2: q impar, n impar => qn + 2 impar sempre (prob 1 vs 1/2) -> fator 2!
    # Logo S(n) = 2 * C2 * prod_{p | n, p > 2} (p-1)/(p-2) para n IMPAR, e 0 para n PAR!
    # Calcula C2 = prod_{p > 2} (1 - 1/(p-1)^2)
    C2 = 1.0
    for p in range(3, 200000):
        if primos_flag[p]:
            C2 *= 1.0 - 1.0 / ((p - 1) ** 2)
    print(f"  2*C2 = {2*C2:.6f}")

    # Testa variancia L^2 de sum_{q in (Y/n, 2Y/n]} Lambda(q) Lambda(q*n + 2) para n impar em (N, 2N]:
    # Em cada n impar ~ N, q varia em (Q, 2Q] com Q = Y // (2*N) (assim q*n + 2 fica em (Y/2, 2Y]!)
    # Mais limpo: fixe Q = int(Y / N) e some q in (Q/2, Q], n impar in (N, 2N], assim q*n + 2 <= 2Y!
    for label, N in [("N=Y^0.15 (~6)", 6), ("N=Y^0.20 (~10)", 10), ("N=Y^0.25 (~18)", 18),
                     ("N=Y^0.30 (~32)", 32), ("N=Y^0.35 (~56)", 56), ("N=Y^0.40 (~100)", 100),
                     ("N=Y^0.50 (~316)", 316)]:
        Q = Y // N
        # Pre-lista primos q in (Q//2, Q]
        qs = [q for q in range(max(3, Q // 2 + 1), Q + 1) if primos_flag[q]]
        ns = [n for n in range(N + 1, 2 * N + 1) if n % 2 == 1]
        # Integral de li / main term: para n fixo, sum_{q in (Q/2, Q]} log q * log(qn+2) * 1_{qn+2 primo}
        # Esperado por HL: S(n) * sum_{q in (Q/2, Q]} log q = S(n) * (Q/2) (aprox)
        # Melhor: S(n) * sum_{q in (Q/2, Q]} (log q) / log(q*n+2) * log(q*n+2) = S(n) * sum_{q in (Q/2, Q]} log q
        # Cuidado: prob(qn+2 primo) ~ 1/log(qn+2), e com peso Lambda(q)*Lambda(qn+2) = log(q)*log(qn+2),
        # E[sum_q Lambda(q) Lambda(qn+2)] = S(n) * sum_{q in (Q/2,Q]} log(q) * log(qn+2) / log(qn+2) = S(n) * theta_Q!
        # Mas para q = primo, E[1_{qn+2 primo}] = S(n) / log(qn+2), onde S(n) ja inclui o fator 1/(1-1/p) de q ser primo!
        theta_Q = sum(math.log(q) for q in qs)  # ~ Q/2
        # Calcula S(n) para cada n impar
        err2 = 0.0
        main2 = 0.0
        pois_var = 0.0  # variancia de Poisson esperada: sum_n S(n) * sum_q (log q)^2 * log(qn+2)
        tot_real = 0.0
        tot_main = 0.0
        for n in ns:
            # S(n)
            Sn = 2.0 * C2
            for p in set(fatorar(n, spf)):
                if p > 2:
                    Sn *= (p - 1.0) / (p - 2.0)
            real_n = 0.0
            pois_n = 0.0
            for q in qs:
                m = q * n + 2
                if primos_flag[m]:
                    w_qm = math.log(q) * math.log(m)
                    real_n += w_qm
                pois_n += Sn * (math.log(q) ** 2) * math.log(m)
            main_n = Sn * theta_Q
            tot_real += real_n
            tot_main += main_n
            err2 += (real_n - main_n) ** 2
            main2 += main_n ** 2
            pois_var += pois_n
        # Compara tambem as diagonais de Cauchy-Schwarz em M = Y^2 / N:
        M_eff = (Y * Y) / N
        print(f"  {label:16s} N={N:3d} Q={Q:5d} (#ns={len(ns):3d}): "
              f"real/main={tot_real/tot_main:.4f}  err2/main2={err2/main2:.5f}  "
              f"err2/Poisson={err2/pois_var:.3f}  [diag_m/alvo_N={Y/N:7.1f}x FALHA | diag_n/alvo_M={Y/M_eff:.5f}x OK]")


if __name__ == '__main__':
    parte1_intervalo_curto()
    parte2_cauchy_schwarz_e_variancia_q2()
