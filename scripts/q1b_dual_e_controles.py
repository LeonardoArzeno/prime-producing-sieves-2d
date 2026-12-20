#!/usr/bin/env python3
"""q1b_dual_e_controles.py -- Auditoria e extensao de Q1b (19/12/2026):
  1. Controle 1D com theta > 0 (que faltou em q1b_cota_inferior.py), comparado a Ford-Maynard.
  2. Extracao exata do DUAL da PL em 2D (pesos de crivo y_k, folgas w(P) <= 0, G1 vs G2, solucao primal F).
  3. Teste direto de Tipo II univariado (so em n = u*v) vs bivariado na PL de Q1b.
  4. Teste da construcao de Ford-Maynard Lema 11.2 (sinais alternados (-1)^(#pequenos)) em 1D e 2D.
"""
import sys, os, time
from collections import Counter, defaultdict
from math import comb, factorial
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q1_fm_bivariado import particoes, visivel, submulticonjuntos
from q1b_cota_inferior import dens1, RHO


def resolve_com_dual(inv, dens, cota, linhas_pl, j0, metodo='highs-ipm'):
    """Resolve min F[j0] s.a. sum_j A[r,j] F[j] = sum_j A[r,j], bounds=cota.
    Devolve (val, F, y_dict, w_vec, dual_obj, res_primal, res_dual_eq)."""
    m = len(inv)
    chaves = list(linhas_pl)
    dados, li, co = [], [], []
    b = np.zeros(len(chaves))
    escs = np.zeros(len(chaves))
    for r, k in enumerate(chaves):
        linha = linhas_pl[k]
        esc = max(abs(v) for v in linha.values())
        escs[r] = esc
        for j, v in linha.items():
            li.append(r); co.append(j); dados.append(v / esc)
            b[r] += v / esc
    A = csr_matrix((dados, (li, co)), shape=(len(chaves), m))
    c = np.zeros(m); c[j0] = 1.0
    res = linprog(c, A_eq=A, b_eq=b, bounds=cota, method=metodo)
    if res.status != 0:
        return None, None, None, None, None, res.message, None
    F = res.x
    # Em scipy HiGHS, para min c^T x s.a. A_eq x = b_eq, lb <= x <= ub:
    # A^T lam + s_lo - s_up = c, com s_lo >= 0, s_up >= 0, e dual_obj = b^T lam (+ lb^T s_lo - ub^T s_up)
    lam = res.eqlin.marginals  # shape (len(chaves),)
    # Desfaz a escala esc e dens[j]:
    # A[r, j] = N(k_r; P_j) * dens[j] / esc[r]
    # Entao (A^T lam)[j] = dens[j] * sum_r (lam[r]/esc[r]) * N(k_r; P_j) = dens[j] * w[j]
    # Atencao ao sinal: c[j] = 1_{j=j0}; no otimo, (A^T lam)[j0] = c[j0] = 1 (pois F[j0] > 0 ou =0),
    # e para j != j0 (se ub=None): (A^T lam)[j] <= c[j] = 0!
    y_dict = {chaves[r]: float(lam[r] / escs[r]) for r in range(len(chaves))}
    ATlam = A.T @ lam
    w_vec = ATlam / np.array(dens)
    dual_obj = float(b @ lam)
    res_p = float(np.max(np.abs(A @ F - b))) if len(chaves) else 0.0
    return float(F[j0]), F, y_dict, w_vec, dual_obj, res_p, res


# ------------------------------------------------------------------ 1. Controle 1D com theta > 0

def teste_1d_theta():
    print("=" * 80)
    print("PARTE 1: CONTROLE 1D COM theta > 0 (Ford-Maynard: gamma=1/2 e gamma=3/5)")
    print("=" * 80)
    # (a) gamma = 1/2, theta = 0.10, theta + nu = 0.40 (analogo 1D exato do nosso 2D theta=0.05, theta+nu=0.20!)
    # (b) gamma = 1/2, theta = 0.05, theta + nu = 0.40
    # (c) gamma = 3/5 (0.60), theta = 0.10, theta + nu = 0.40 -> P in A*, (B) FALHA (1-gamma=0.40=theta+nu)!
    #     Testa Teorema 2.3(b) de Ford-Maynard: P_eps = (0.60-eps, 0.10+eps, 0.30-2eps) tem salto finito!
    configs = [
        ("1D gamma=1/2, theta=0.10, th+nu=0.40 (analogo 1D de A2)", 0.5, 0.10, 0.30, [30, 40, 50, 60, 80, 100]),
        ("1D gamma=1/2, theta=0.05, th+nu=0.40",                   0.5, 0.05, 0.35, [40, 60, 80, 100]),
        ("1D gamma=1/2, theta=0.10, th+nu=0.35",                   0.5, 0.10, 0.25, [40, 60, 80]),
        ("1D gamma=0.58, theta=0.12, th+nu=0.38 (P_eps de FM Thm2.3b)", 0.58, 0.12, 0.26, [50, 100]),
    ]
    for titulo, gam, th, nu, Ks in configs:
        print(f"\n### {titulo}")
        for K in Ks:
            t = round(th * K)
            w = round((th + nu) * K) - t
            ok = lambda k: not (max(t, 1) <= k <= t + w)
            pats = list(particoes(K, ok=ok))
            if t >= 1 and w >= t:
                pats = [P for P in pats if sum(p for p in P if p < t) <= t - 1]
            inv = [P for P in pats if not visivel(P, t, w)]
            if len(inv) > 25000:
                print(f"  K={K} t={t} w={w}: ninv={len(inv)} (acima do teto)")
                continue
            j0 = {P: j for j, P in enumerate(inv)}.get((K,))
            dens = [dens1(P, K) for P in inv]
            lim = gam * K
            for conv in ('estrito', 'frouxo'):
                valido = (lambda s: s < lim - 1e-9) if conv == 'estrito' else (lambda s: s <= lim + 1e-9)
                R = [j for j, P in enumerate(inv) if not valido(K - P[0])]
                mp = set(P[1:] for P in inv if valido(K - P[0]))
                pl = defaultdict(dict)
                for j, P in enumerate(inv):
                    for D, N in submulticonjuntos(P):
                        if D in mp and valido(sum(D)):
                            pl[D][j] = N * dens[j]
                c_unb = [(0, None)] * len(inv)
                c_bd = [(0, 1 + 2 ** (RHO * len(P))) for P in inv]
                v_u, F_u, y_u, w_u, dobj_u, rp_u, _ = resolve_com_dual(inv, dens, c_unb, pl, j0)
                v_b, F_b, _, _, _, _, _ = resolve_com_dual(inv, dens, c_bd, pl, j0)
                mR = sum(dens[j] for j in R)
                maxF = float(np.max(F_u)) if F_u is not None else -1
                n_wneg = int(np.sum(w_u < -1e-7)) if w_u is not None else -1
                min_w = float(np.min(w_u)) if w_u is not None else 0
                print(f"  K={K:3d} t={t:2d} w={w:2d} {conv:7s} ninv={len(inv):5d} R={len(R):4d} mR={mR:7.4f} "
                      f"C-={v_u:.6f} C-_bd={v_b:.6f} maxF={maxF:6.2f} w<0:{n_wneg:4d} min_w={min_w:7.3f} res={rp_u:.1e}")


# ------------------------------------------------------------------ 2. Dual exato em 2D

def monta_2d_rapido(n, t, w, conv):
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    lados = list(particoes(n, ok=ok))
    if t >= 1 and w >= t:
        lados = [a for a in lados if sum(p for p in a if p < t) <= t - 1]
    inv = [(a, b) for a in lados for b in lados if not visivel(a + b, t, w)]
    j0 = {P: j for j, P in enumerate(inv)}.get(((n,), (n,)))
    valido = (lambda s: s < n) if conv == 'estrito' else (lambda s: s <= n)
    dens = [dens1(a, n) * dens1(b, n) for a, b in inv]
    R2 = [j for j, (a, b) in enumerate(inv) if not valido(2 * n - a[0] - b[0])]
    mp = set((a[1:], b[1:]) for (a, b) in inv if valido(2 * n - a[0] - b[0]))
    cand = {}
    for a in set(x for P in inv for x in P):
        lst = []
        for S, N in submulticonjuntos(a):
            sS = sum(S)
            if not S or n - sS >= S[0]:
                lst.append((S, sS, N))
        cand[a] = lst
    pl = defaultdict(dict)
    for j, (a, b) in enumerate(inv):
        for S, sS, Na in cand[a]:
            for T, sT, Nb in cand[b]:
                if valido(sS + sT) and (S, T) in mp:
                    pl[(S, T)][j] = Na * Nb * dens[j]
    return inv, dens, j0, R2, pl


def teste_dual_2d():
    print("\n" + "=" * 80)
    print("PARTE 2: EXTRACAO DO DUAL EXATO EM 2D (crivo explicito, G1 vs G2, padroes ativos)")
    print("=" * 80)
    casos = [
        ("A2 theta=0.05, th+nu=0.20", 30, 3, 9, 'estrito'),
        ("A2 theta=0.05, th+nu=0.20", 40, 4, 12, 'estrito'),
        ("A2 theta=0.05, th+nu=0.20", 50, 5, 15, 'estrito'),
        ("A2 theta=0.05, th+nu=0.20", 60, 6, 18, 'estrito'),
        ("A2 theta=0.05, th+nu=0.20", 30, 3, 9, 'frouxo'),
        ("A2 theta=0.05, th+nu=0.20", 50, 5, 15, 'frouxo'),
        ("B2 theta=0.10, th+nu=0.20", 30, 6, 6, 'estrito'),
        ("B2 theta=0.10, th+nu=0.20", 40, 8, 8, 'estrito'),
        ("theta=0, nu=0.131",         61, 0, 16, 'estrito'),
    ]
    for nome, n, t, w, conv in casos:
        t0 = time.time()
        inv, dens, j0, R2, pl = monta_2d_rapido(n, t, w, conv)
        R2set = set(R2)
        cota = [(0, None)] * len(inv)
        val, F, y_dict, w_vec, dobj, rp, res = resolve_com_dual(inv, dens, cota, pl, j0)
        # Verifica validade de crivo: w[j0] == 1, w[j] <= 0 para j != j0
        w_j0 = w_vec[j0]
        w_outros = np.delete(w_vec, j0)
        max_w_outros = float(np.max(w_outros))
        # Soma 1 + sum_{j != j0} dens[j] * w[j]
        dual_check = 1.0 + float(sum(dens[j] * w_vec[j] for j in range(len(inv)) if j != j0))
        # Classifica testes duais ativos (|y_k| > 1e-6): G1 vs G2
        # Em 2D, um teste (S, T) tem partes grandes (> t+w) e pequenas (< t).
        # Pertence a G2 se sum(grandes de S+T) + (t-1) >= n (isto e, juntar parte lisa ate t-1 passa do nivel n!)
        L = t + w
        y_ativos = [(k, v) for k, v in y_dict.items() if abs(v) > 1e-6]
        n_y_g1, n_y_g2, n_y_com_peq = 0, 0, 0
        for (S, T), v in y_ativos:
            grandes = [p for p in S + T if p > L]
            peq = [p for p in S + T if p < t]
            if peq:
                n_y_com_peq += 1
            if t >= 1 and sum(grandes) + (t - 1) >= n:
                n_y_g2 += 1
            else:
                n_y_g1 += 1
        # Deficit por classe: quais padroes P tem w(P) < -1e-6?
        def_R2 = sum(dens[j] * w_vec[j] for j in R2 if w_vec[j] < -1e-6)
        def_fora = sum(dens[j] * w_vec[j] for j in range(len(inv)) if j != j0 and j not in R2set and w_vec[j] < -1e-6)
        # Decomposicao do deficit por numero de partes grandes e pequenas
        por_tipo = defaultdict(lambda: [0, 0.0, 0.0])  # [count, sum_dens, sum_dens*w]
        for j, (a, b) in enumerate(inv):
            if j == j0: continue
            if w_vec[j] < -1e-6:
                ng_a = sum(1 for p in a if p > L)
                ng_b = sum(1 for p in b if p > L)
                np_tot = sum(1 for p in a + b if p < t)
                key = (min(ng_a, ng_b), max(ng_a, ng_b), np_tot, j in R2set)
                por_tipo[key][0] += 1
                por_tipo[key][1] += dens[j]
                por_tipo[key][2] += dens[j] * w_vec[j]
        # Solucao primal: onde F > 1?
        maxF = float(np.max(F))
        jmax = int(np.argmax(F))
        n_F0 = int(np.sum(F < 1e-6))
        print(f"\n[{nome}] n={n} t={t} w={w} {conv} ({time.time()-t0:.2f}s)")
        print(f"  C-={val:.6f}  dual_check={dual_check:.6f}  w(gemeo)={w_j0:.6f}  max_w(outros)={max_w_outros:.2e}  res={rp:.1e}")
        print(f"  y ativos={len(y_ativos)}/{len(y_dict)} (com_peq={n_y_com_peq}, G1={n_y_g1}, G2={n_y_g2})")
        print(f"  deficit total={val-1:.6f}  em R2={def_R2:.6f}  fora de R2={def_fora:.6f}")
        print(f"  primal: F=0 em {n_F0}/{len(inv)}, max F={maxF:.3f} em {inv[jmax]} (inR2={jmax in R2set})")
        # Mostra top-6 tipos que criam o deficit
        top = sorted(por_tipo.items(), key=lambda kv: kv[1][2])[:8]
        for (ga, gb, npeq, inR), (cnt, sd, sdw) in top:
            print(f"    deficit tipo (g={ga}+{gb}, peq={npeq}, R2={inR}): cnt={cnt:4d}  dens={sd:.5f}  sum(d*w)={sdw:+.6f}  media_w={sdw/sd:+.3f}")
        # Se n == 30 e t == 3, imprime alguns y_k e w(P) explicitos para enxergar a formula do crivo!
        if n == 30 and t == 3 and conv == 'estrito':
            print("  -- Amostra de pesos duais y_{(S,T)} (n=30, t=3, estrito):")
            for (S, T), v in sorted(y_ativos, key=lambda kv: (len(kv[0][0])+len(kv[0][1]), kv[0][0], kv[0][1]))[:35]:
                print(f"     y({S} | {T}) = {v:+.6f}")


# ------------------------------------------------------------------ 3. Tipo II univariado vs bivariado em 2D

def teste_univariado_2d():
    print("\n" + "=" * 80)
    print("PARTE 3: TIPO II UNIVARIADO (so n = u*v) vs BIVARIADO na PL de Q1b")
    print("=" * 80)
    # No Tipo II univariado, conhecemos apenas sum_{a+b = M} dens(a|b) (F(a|b) - 1) = 0
    # para cada multiconjunto VISIVEL M = sorted(a + b).
    # Padroes visiveis cujo multiconjunto M tem >= 2 divisoes em duas metades de soma n
    # NAO ficam travados em F(a|b) = 1 individualmente; so a soma das suas divisoes fica!
    for n, t, w in [(10, 1, 3), (12, 1, 3), (14, 1, 4), (16, 2, 4), (18, 2, 5)]:
        ok = lambda k: True
        lados = list(particoes(n))
        todos = [(a, b) for a in lados for b in lados]
        # Nota: todos os pares (a,b) de particoes de n que tem >= 2 divisoes podem ser livres no univariado!
        # Agrupa por multiconjunto M = tuple(sorted(a+b, reverse=True))
        por_M = defaultdict(list)
        for P in todos:
            M = tuple(sorted(P[0] + P[1], reverse=True))
            por_M[M].append(P)
        # Padroes visiveis com 1 so divisao (ou 2 simetricas (a|b),(b|a) -> pela simetria F(a|b)=F(b|a)=1!)
        # So ficam livres os visiveis cujo M tem >= 2 divisoes NAO SIMETRICAS!
        livres_uni = []
        vis_livres_M = {}
        for M, plist in por_M.items():
            eh_vis = visivel(M, t, w)
            if not eh_vis:
                livres_uni.extend(plist)
            else:
                # checa quantas divisoes nao ordenadas {a, b} existem
                nao_ord = set(tuple(sorted((a, b))) for a, b in plist)
                if len(nao_ord) >= 2:
                    vis_livres_M[M] = plist
                    livres_uni.extend(plist)
        inv_bi = [P for P in todos if not visivel(P[0] + P[1], t, w)]
        print(f"\n  n={n} t={t} w={w}: total={len(todos)}, inv_bi={len(inv_bi)}, "
              f"livres_uni={len(livres_uni)} (extra visiveis com >=2 divisoes nao simetricas: {len(livres_uni)-len(inv_bi)}, em {len(vis_livres_M)} multisets)")
        if len(livres_uni) > 8000:
            print("    (grande demais para enumerar todos sub-testes aqui; pulando PL completa)")
            continue
        # Monta PL completa no univariado para estrito
        dens_u = [dens1(a, n) * dens1(b, n) for a, b in livres_uni]
        idx_u = {P: j for j, P in enumerate(livres_uni)}
        j0_u = idx_u[((n,), (n,))]
        linhas_u = defaultdict(dict)
        # Restricoes Tipo I (estrito: sum S + sum T < n)
        for j, (a, b) in enumerate(livres_uni):
            sa = list(submulticonjuntos(a))
            sb = list(submulticonjuntos(b))
            for S, Na in sa:
                sS = sum(S)
                for T, Nb in sb:
                    if sS + sum(T) < n:
                        linhas_u[('I', S, T)][j] = Na * Nb * dens_u[j]
        # Restricoes Tipo II univariado: para cada M visivel com >=2 divisoes, sum_{P in M} dens(P) (F(P)-1) = 0
        for M, plist in vis_livres_M.items():
            for P in plist:
                j = idx_u[P]
                linhas_u[('II', M)][j] = dens_u[j]
        v_uni, _, _, _, _, rp_u, _ = resolve_com_dual(livres_uni, dens_u, [(0, None)] * len(livres_uni), linhas_u, j0_u)
        # Compara com bivariado
        inv_b, dens_b, j0_b, _, pl_b = monta_2d_rapido(n, t, w, 'estrito')
        v_bi, _, _, _, _, rp_b, _ = resolve_com_dual(inv_b, dens_b, [(0, None)] * len(inv_b), pl_b, j0_b)
        print(f"    C-_bivariado = {v_bi:.6f} (res={rp_b:.1e})  vs  C-_univariado = {v_uni:.6f} (res={rp_u:.1e})  diff = {v_uni - v_bi:+.6f}")


if __name__ == '__main__':
    teste_1d_theta()
    teste_dual_2d()
    teste_univariado_2d()
