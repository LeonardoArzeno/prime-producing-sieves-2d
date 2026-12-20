#!/usr/bin/env python3
# q1b_cota_inferior.py -- (Q1b) de 19/12/2026: cota inferior C- e C-_bd para gemeos no modelo discreto.
# Criterios escritos antes: criterios_q1b.md (mesma pasta). Usa as funcoes de q1_fm_bivariado.py.
#
# Uso:  python q1b_cota_inferior.py piloto | controles | series
#
# F(P) = media de a_X na classe P (P invisivel); F = 1 nos visiveis (Tipo II).
# Tipo I: sum_P N(S,T;P) dens(P) (F(P) - 1) = 0 nos testes de par maximo dos invisiveis fora de R2
#         (geram todos os testes, pela Q1; o residuo em todos os testes e conferido no fim).
# C-    = min F(gemeos), F >= 0.      C-_bd = o mesmo com F(P) <= 1 + 2^(RHO * partes(P)).

import sys, os, time
from math import factorial
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy import integrate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q1_fm_bivariado import particoes, visivel, submulticonjuntos

RHO = 1
TETO = 60000          # maximo de padroes invisiveis por caso
TETO_TESTES = 400000  # acima disso o residuo e conferido so nos testes do programa linear


def dens1(partes, total):
    """Regra do ponto medio para prod d(beta)/beta: total / prod(partes) / prod(multiplicidades!)."""
    d = float(total)
    for p in partes:
        d /= p
    for m in Counter(partes).values():
        d /= factorial(m)
    return d


def resolve(inv, dens, cota, linhas_pl, linhas_todas, j0, metodo='highs'):
    """Programa linear: min F[j0] com as linhas de igualdade dadas. Devolve (valor, F, residuo)."""
    m = len(inv)
    chaves = list(linhas_pl)
    dados, li, co = [], [], []
    b = np.zeros(len(chaves))
    for r, k in enumerate(chaves):
        linha = linhas_pl[k]
        esc = max(abs(v) for v in linha.values())
        for j, v in linha.items():
            li.append(r); co.append(j); dados.append(v / esc)
            b[r] += v / esc
    A = csr_matrix((dados, (li, co)), shape=(len(chaves), m))
    c = np.zeros(m); c[j0] = 1.0
    res = linprog(c, A_eq=A, b_eq=b, bounds=cota, method=metodo)
    if res.status != 0:
        return None, None, res.message
    F = res.x
    pior = 0.0
    for k, linha in linhas_todas.items():
        s = sum(v * (F[j] - 1.0) for j, v in linha.items())
        tot = sum(abs(v) for v in linha.values())
        pior = max(pior, abs(s) / tot)
    return float(F[j0]), F, pior


# ------------------------------------------------------------------ 2 dimensoes

def caso_2d(n, t, w, conv):
    t0 = time.time()
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    lados = list(particoes(n, ok=ok))
    if t >= 1 and w >= t:
        lados = [a for a in lados if sum(p for p in a if p < t) <= t - 1]
    if len(lados) ** 2 > 50 * TETO:
        return dict(n=n, t=t, w=w, conv=conv, status='nao rodado (tamanho)')
    inv = [(a, b) for a in lados for b in lados if not visivel(a + b, t, w)]
    if len(inv) > TETO:
        return dict(n=n, t=t, w=w, conv=conv, ninv=len(inv), status='nao rodado (tamanho)')
    j0 = {P: j for j, P in enumerate(inv)}.get(((n,), (n,)))
    if j0 is None:
        return dict(n=n, t=t, w=w, conv=conv, status='(n|n) visivel')
    valido = (lambda s: s < n) if conv == 'estrito' else (lambda s: s <= n)
    dens = [dens1(a, n) * dens1(b, n) for a, b in inv]
    R2 = [j for j, (a, b) in enumerate(inv) if not valido(2 * n - a[0] - b[0])]
    mp = set((a[1:], b[1:]) for j, (a, b) in enumerate(inv) if valido(2 * n - a[0] - b[0]))
    todas = defaultdict(dict)
    nsub = 0
    for j, (a, b) in enumerate(inv):
        sa, sb = list(submulticonjuntos(a)), list(submulticonjuntos(b))
        nsub += len(sa) * len(sb)
        for S, Na in sa:
            sS = sum(S)
            for T, Nb in sb:
                if valido(sS + sum(T)):
                    todas[(S, T)][j] = Na * Nb * dens[j]
    pl = {k: todas[k] for k in mp}
    conferir = todas if len(todas) <= TETO_TESTES else pl
    massa_R2 = sum(dens[j] for j in R2)
    massa_R2_lisa = sum(dens[j] for j in R2 if min(inv[j][0] + inv[j][1]) < t)
    out = dict(n=n, t=t, w=w, conv=conv, theta=round(t / (2 * n), 4), nu=round(w / (2 * n), 4),
               ninv=len(inv), R2=len(R2), massa_R2=round(massa_R2, 4), massa_R2_lisa=round(massa_R2_lisa, 4))
    for nome, cota in (('Cmenos', [(0, None)] * len(inv)),
                       ('Cmenos_bd', [(0, 1 + 2 ** (RHO * (len(a) + len(b)))) for a, b in inv])):
        v, F, r = resolve(inv, dens, cota, pl, conferir, j0)
        out[nome] = (round(v, 6) if v is not None else f'falhou:{r}')
        if v is not None:
            out['res_' + nome] = f'{r:.1e}'
    out['seg'] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------ 1 dimensao (controles)

def integral_fm(nu):
    """I(nu) do Teorema 2.7 (a): int db1 db2 / (b1 b2 b3), nu <= b1 <= b2 <= b3 <= 1/2, b3 = 1 - b1 - b2."""
    if nu >= 1 / 3:
        return 0.0
    f = lambda b2, b1: 1.0 / (b1 * b2 * (1 - b1 - b2))
    v, _ = integrate.dblquad(f, nu, 1 / 3, lambda b1: max(b1, 0.5 - b1), lambda b1: (1 - b1) / 2,
                             epsabs=1e-12, epsrel=1e-12)
    return v


def caso_1d(K, t, w):
    t0 = time.time()
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    pats = list(particoes(K, ok=ok))
    if t >= 1 and w >= t:
        pats = [P for P in pats if sum(p for p in P if p < t) <= t - 1]
    inv = [P for P in pats if not visivel(P, t, w)]
    j0 = {P: j for j, P in enumerate(inv)}.get((K,))
    dens = [dens1(P, K) for P in inv]
    valido = lambda s: 2 * s < K
    R = [j for j, P in enumerate(inv) if not valido(K - P[0])]
    mp = set(P[1:] for P in inv if valido(K - P[0]))
    todas = defaultdict(dict)
    for j, P in enumerate(inv):
        for D, N in submulticonjuntos(P):
            if valido(sum(D)):
                todas[D][j] = N * dens[j]
    pl = {k: todas[k] for k in mp}
    R3 = sum(dens[j] for j in R if len(inv[j]) == 3)
    out = dict(K=K, t=t, w=w, nu=round(w / K, 4), ninv=len(inv), R=len(R),
               identidade_1menos2R3=round(1 - 2 * R3, 6))
    for nome, cota in (('Cmenos', [(0, None)] * len(inv)),
                       ('Cmenos_bd', [(0, 1 + 2 ** (RHO * len(P))) for P in inv])):
        v, F, r = resolve(inv, dens, cota, pl, todas, j0)
        out[nome] = (round(v, 6) if v is not None else f'falhou:{r}')
        if v is not None:
            out['res_' + nome] = f'{r:.1e}'
    if t == 0:
        out['continuo_1menos2I(w/K)'] = round(1 - 2 * integral_fm(w / K), 6)
        out['continuo_1menos2I((w+.5)/K)'] = round(1 - 2 * integral_fm((w + 0.5) / K), 6)
    out['seg'] = round(time.time() - t0, 1)
    return out


def fmt(d):
    return '  '.join(f'{k}={v}' for k, v in d.items())


def principal():
    modo = sys.argv[1] if len(sys.argv) > 1 else 'piloto'
    print(f'# q1b_cota_inferior.py modo={modo} RHO={RHO}', flush=True)
    if modo == 'piloto':
        print(fmt(caso_1d(31, 0, 7)), flush=True)
        print(fmt(caso_2d(13, 0, 2, 'estrito')), flush=True)
        print(fmt(caso_2d(13, 2, 3, 'estrito')), flush=True)
        print(fmt(caso_2d(13, 0, 4, 'estrito')), flush=True)
    elif modo == 'controles':
        print('## C1: Teorema 2.7 (a), K = 105', flush=True)
        for w in (21, 24, 27, 30, 33):
            print(fmt(caso_1d(105, 0, w)), flush=True)
        print('## C2: Teorema 2.7 (b), (c), K = 199', flush=True)
        for w in (32, 33, 34):
            print(fmt(caso_1d(199, 0, w)), flush=True)
        print('## C3: 2 dimensoes com R2 vazio (previsto C- = C-_bd = 1)', flush=True)
        for args in ((25, 0, 8), (25, 3, 9), (31, 4, 11), (31, 0, 10)):
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d(*args, conv)), flush=True)
    elif modo == 'series':
        series = {
            'A (theta~0,06; theta+nu~0,20)': lambda n: (round(0.12 * n), round(0.4 * n)),
            'B (theta~0,10; theta+nu~0,22)': lambda n: (round(0.2 * n), round(0.44 * n)),
            'C (theta=0; nu~0,14)': lambda n: (0, round(0.28 * n)),
        }
        for nome, f in series.items():
            print(f'## serie {nome}', flush=True)
            for n in (25, 31, 41, 51, 61):
                t, tw = f(n)
                w = tw - t
                for conv in ('estrito', 'frouxo'):
                    print(fmt(caso_2d(n, t, w, conv)), flush=True)


def caso_2d_rapido(n, t, w, conv, amostra=300, semente=7):
    """Mesma conta de caso_2d, montando so as linhas de par maximo.
    Vale quando 3(t+w+1) > n e t <= w: cada lado tem no maximo 2 partes grandes (>= t+w+1), e um
    teste de par maximo (S, T) tem no maximo uma parte grande em S e em T.
    O residuo e conferido nas linhas do programa e numa amostra de outros testes validos."""
    import random
    t0 = time.time()
    L = t + w
    assert t <= w and 3 * (L + 1) > n
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    lados = list(particoes(n, ok=ok))
    if t >= 1:
        lados = [a for a in lados if sum(p for p in a if p < t) <= t - 1]
    inv = [(a, b) for a in lados for b in lados if not visivel(a + b, t, w)]
    if len(inv) > TETO:
        return dict(n=n, t=t, w=w, conv=conv, ninv=len(inv), status='nao rodado (tamanho)')
    j0 = {P: j for j, P in enumerate(inv)}.get(((n,), (n,)))
    valido = (lambda s: s < n) if conv == 'estrito' else (lambda s: s <= n)
    dens = [dens1(a, n) * dens1(b, n) for a, b in inv]
    R2 = [j for j, (a, b) in enumerate(inv) if not valido(2 * n - a[0] - b[0])]
    mp = set((a[1:], b[1:]) for (a, b) in inv if valido(2 * n - a[0] - b[0]))

    def candidatos(lado):
        # sub-multiconjuntos com no maximo uma parte grande e com n - soma >= max(L+1, maior parte)
        grandes = [p for p in lado if p > L]
        peq = tuple(p for p in lado if p < t)
        escolhas = [()] + [(g,) for g in sorted(set(grandes), reverse=True)]
        out = []
        for gsel in escolhas:
            Ng = 1 if not gsel else grandes.count(gsel[0])
            for sp, Np in submulticonjuntos(peq):
                S = tuple(sorted(gsel + sp, reverse=True))
                sS = sum(S)
                if n - sS >= max(L + 1, S[0] if S else 0):
                    out.append((S, sS, Ng * Np))
        return out

    pl = defaultdict(dict)
    for j, (a, b) in enumerate(inv):
        ca, cb = candidatos(a), candidatos(b)
        for S, sS, Na in ca:
            for T, sT, Nb in cb:
                if valido(sS + sT) and (S, T) in mp:
                    pl[(S, T)][j] = Na * Nb * dens[j]
    # amostra de testes validos quaisquer, para conferir o residuo
    rng = random.Random(semente)
    amostra_linhas = {}
    for _ in range(amostra):
        a, b = inv[rng.randrange(len(inv))]
        S = tuple(sorted(rng.sample(a, rng.randrange(len(a) + 1)), reverse=True))
        T = tuple(sorted(rng.sample(b, rng.randrange(len(b) + 1)), reverse=True))
        if valido(sum(S) + sum(T)) and (S, T) not in amostra_linhas:
            amostra_linhas[(S, T)] = None
    contas = [(Counter(a), Counter(b)) for a, b in inv]
    for (S, T) in list(amostra_linhas):
        linha = {}
        cs, ct = Counter(S), Counter(T)
        for j, (ca, cb) in enumerate(contas):
            N = 1
            for k, m in cs.items():
                if ca[k] < m:
                    N = 0; break
                N *= comb_(ca[k], m)
            if N:
                for k, m in ct.items():
                    if cb[k] < m:
                        N = 0; break
                    N *= comb_(cb[k], m)
            if N:
                linha[j] = N * dens[j]
        amostra_linhas[(S, T)] = linha
    out = dict(n=n, t=t, w=w, conv=conv, theta=round(t / (2 * n), 4), nu=round(w / (2 * n), 4),
               ninv=len(inv), R2=len(R2), linhas_pl=len(pl), nnz=sum(len(v) for v in pl.values()),
               massa_R2=round(sum(dens[j] for j in R2), 4))
    conferir = dict(pl); conferir.update(amostra_linhas)
    for nome, cota in (('Cmenos', [(0, None)] * len(inv)),
                       ('Cmenos_bd', [(0, 1 + 2 ** (RHO * (len(a) + len(b)))) for a, b in inv])):
        v, F, r = resolve(inv, dens, cota, pl, conferir, j0)
        out[nome] = (round(v, 6) if v is not None else f'falhou:{r}')
        if v is not None:
            out['res_' + nome] = f'{r:.1e}'
    out['seg'] = round(time.time() - t0, 1)
    return out


def caso_2d_v2(n, t, w, conv, amostra=300, semente=7):
    """Montagem geral (qualquer t, w): so as linhas de par maximo, resolvedor highs-ipm.
    (S, T) entra se S, T sao submulticonjuntos dos lados com n - soma >= maior parte, e (S, T) e o
    teste de par maximo de algum invisivel fora de R2. Residuo: linhas do programa + amostra."""
    import random
    t0 = time.time()
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    lados = list(particoes(n, ok=ok))
    if t >= 1 and w >= t:
        lados = [a for a in lados if sum(p for p in a if p < t) <= t - 1]
    if len(lados) ** 2 > 50 * TETO:
        return dict(n=n, t=t, w=w, conv=conv, lados=len(lados), status='nao rodado (tamanho)')
    inv = [(a, b) for a in lados for b in lados if not visivel(a + b, t, w)]
    if len(inv) > TETO:
        return dict(n=n, t=t, w=w, conv=conv, ninv=len(inv), status='nao rodado (tamanho)')
    j0 = {P: j for j, P in enumerate(inv)}.get(((n,), (n,)))
    if j0 is None:
        return dict(n=n, t=t, w=w, conv=conv, status='(n|n) visivel')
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
    rng = random.Random(semente)
    amostra_linhas = {}
    for _ in range(amostra):
        a, b = inv[rng.randrange(len(inv))]
        S = tuple(sorted(rng.sample(a, rng.randrange(len(a) + 1)), reverse=True))
        T = tuple(sorted(rng.sample(b, rng.randrange(len(b) + 1)), reverse=True))
        if valido(sum(S) + sum(T)):
            amostra_linhas[(S, T)] = None
    contas = [(Counter(a), Counter(b)) for a, b in inv]
    for (S, T) in list(amostra_linhas):
        linha, cs, ct = {}, Counter(S), Counter(T)
        for j, (ca, cb) in enumerate(contas):
            N = 1
            for k, m in cs.items():
                if ca[k] < m:
                    N = 0; break
                N *= comb_(ca[k], m)
            if N:
                for k, m in ct.items():
                    if cb[k] < m:
                        N = 0; break
                    N *= comb_(cb[k], m)
            if N:
                linha[j] = N * dens[j]
        amostra_linhas[(S, T)] = linha
    out = dict(n=n, t=t, w=w, conv=conv, theta=round(t / (2 * n), 4), nu=round(w / (2 * n), 4),
               ninv=len(inv), R2=len(R2), linhas_pl=len(pl), nnz=sum(len(v) for v in pl.values()),
               massa_R2=round(sum(dens[j] for j in R2), 4))
    conferir = dict(pl); conferir.update(amostra_linhas)
    for nome, cota in (('Cmenos', [(0, None)] * len(inv)),
                       ('Cmenos_bd', [(0, 1 + 2 ** (RHO * (len(a) + len(b)))) for a, b in inv])):
        v, F, r = resolve(inv, dens, cota, pl, conferir, j0, metodo='highs-ipm')
        out[nome] = (round(v, 6) if v is not None else f'falhou:{r}')
        if v is not None:
            out['res_' + nome] = f'{r:.1e}'
    out['seg'] = round(time.time() - t0, 1)
    return out


def modos_v2(modo):
    import re
    if modo == 'confere_v2':
        print('# confere_v2: montagem geral + highs-ipm contra os 30 casos de q1b_series_saida.txt', flush=True)
        for ln in open('q1b_series_saida.txt', encoding='utf-8'):
            if ln.startswith('n='):
                d = dict(re.findall(r'(\w+)=(\S+)', ln))
                r = caso_2d_v2(int(d['n']), int(d['t']), int(d['w']), d['conv'])
                r['lento_Cmenos'] = d['Cmenos']; r['lento_Cmenos_bd'] = d['Cmenos_bd']
                r['igual'] = (abs(float(r['Cmenos']) - float(d['Cmenos'])) < 1e-5 and
                              abs(float(r['Cmenos_bd']) - float(d['Cmenos_bd'])) < 1e-5)
                print(fmt(r), flush=True)
    elif modo == 'serie_exata':
        print('# serie A2: theta = 0,05, theta + nu = 0,20 exatos', flush=True)
        for n in (30, 40, 50, 60, 70, 80):
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d_v2(n, n // 10, 2 * n // 5 - n // 10, conv)), flush=True)
        print('# serie B2: theta = nu = 0,10 exatos', flush=True)
        for n in (30, 40, 50):
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d_v2(n, n // 5, n // 5, conv)), flush=True)
    elif modo == 'varre_nu2':
        print('# varre_nu2: theta = 0', flush=True)
        for n, ws in ((61, range(10, 21)), (41, range(6, 15))):
            for w in ws:
                for conv in ('estrito', 'frouxo'):
                    print(fmt(caso_2d_v2(n, 0, w, conv)), flush=True)
    elif modo == 'extra2':
        print('# extra2 (pre-registrado: n = 71, 81, 91 nas series A e B arredondadas)', flush=True)
        for nome, f in (('A', lambda n: (round(0.12 * n), round(0.4 * n))),
                        ('B', lambda n: (round(0.2 * n), round(0.44 * n)))):
            print(f'## serie {nome}', flush=True)
            for n in (71, 81, 91):
                t, tw = f(n)
                for conv in ('estrito', 'frouxo'):
                    print(fmt(caso_2d_v2(n, t, tw - t, conv)), flush=True)


def comb_(a, b):
    from math import comb
    return comb(a, b)


def confere_rapido():
    """Controle: a versao rapida tem de reproduzir a lenta (series A e B, n <= 61)."""
    print('# confere_rapido: versao rapida contra a lenta', flush=True)
    for f in (lambda n: (round(0.12 * n), round(0.4 * n)), lambda n: (round(0.2 * n), round(0.44 * n))):
        for n in (25, 31, 41, 51, 61):
            t, tw = f(n)
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d_rapido(n, t, tw - t, conv)), flush=True)


def extra():
    """Acrescentado DEPOIS de ver as series (n ate 61): n = 71, 81, 91 nas series A e B,
    para ver se as convencoes estrita e frouxa continuam se aproximando."""
    print('# extra (decidido depois de ver n <= 61)', flush=True)
    for nome, f in (('A', lambda n: (round(0.12 * n), round(0.4 * n))),
                    ('B', lambda n: (round(0.2 * n), round(0.44 * n)))):
        print(f'## serie {nome}', flush=True)
        for n in (71, 81, 91):
            t, tw = f(n)
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d_rapido(n, t, tw - t, conv)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'extra':
        extra()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'confere_rapido':
        confere_rapido()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] in ('confere_v2', 'serie_exata', 'varre_nu2', 'extra2'):
        modos_v2(sys.argv[1])
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == 'varre_nu':
        # theta = 0, n = 61, w = 6..20 (acrescimo escrito antes de rodar, criterios_q1b.md)
        print('# varre_nu: theta = 0, n = 61', flush=True)
        for w in range(6, 21):
            for conv in ('estrito', 'frouxo'):
                print(fmt(caso_2d(61, 0, w, conv)), flush=True)
        sys.exit(0)
    principal()
