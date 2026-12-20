#!/usr/bin/env python3
# q1_fm_bivariado.py -- (Q1) de 19/12/2026: Ford-Maynard em dimensao 2 para {X^2 - 1}, modelo discreto.
# Criterios escritos antes: criterios_q1.md (mesma pasta).
#
# Uso:  python q1_fm_bivariado.py piloto      (casos pequenos, segundos)
#       python q1_fm_bivariado.py controles   (1 dimensao, Ford-Maynard Teorema 2.2; controle sem d = 1)
#       python q1_fm_bivariado.py grade       (2 dimensoes, n em {25, 31})
#
# Modelo: unidade x^{1/(2n)}; padrao (a | b), a e b particoes de n (u = X - 1, v = X + 1).
# Visivel: submulticonjunto nao vazio de a+b com soma em [t, t+w]. g = 0 nos visiveis.
# Tipo I bivariado: testes (S <= a, T <= b) com |S| + |T| < n (estrito) ou <= n (frouxo).
# Determinado <=> e_(n|n) no espaco das linhas <=> coluna dos gemeos (posta por ultimo) e pivo.

import sys, time, itertools
from math import comb
from collections import Counter, defaultdict
import numpy as np

PRIMOS = (131071, 65521)
TETO_COLUNAS = 2500


def particoes(n, maxparte=None, ok=None):
    """Particoes de n em partes decrescentes, com ok(parte) verdadeiro."""
    if maxparte is None:
        maxparte = n
    if n == 0:
        yield ()
        return
    for k in range(min(n, maxparte), 0, -1):
        if ok is None or ok(k):
            for resto in particoes(n - k, k, ok):
                yield (k,) + resto


def visivel(partes, t, w):
    """Algum submulticonjunto NAO VAZIO com soma em [max(t,1), t+w]?"""
    lo, hi = max(t, 1), t + w
    if hi < lo:
        return False
    s = 1
    for p in partes:
        s |= s << p
    s &= ~1  # tira a soma vazia
    mascara = ((1 << (hi + 1)) - 1) ^ ((1 << lo) - 1)
    return (s & mascara) != 0


def submulticonjuntos(partes):
    """(sub, N): sub em ordem decrescente, N = numero de maneiras (produto de binomiais)."""
    c = Counter(partes)
    chaves = sorted(c, reverse=True)
    for escolha in itertools.product(*[range(c[k] + 1) for k in chaves]):
        sub, N = [], 1
        for k, j in zip(chaves, escolha):
            sub.extend([k] * j)
            N *= comb(c[k], j)
        yield tuple(sub), N


def posto_mod_p(A, p):
    """Eliminacao gaussiana mod p. Devolve (posto, lista das colunas pivo)."""
    A = A.copy() % p
    nl, nc = A.shape
    linha, pivos = 0, []
    for col in range(nc):
        if linha >= nl:
            break
        nz = np.nonzero(A[linha:, col])[0]
        if nz.size == 0:
            continue
        piv = linha + nz[0]
        if piv != linha:
            A[[linha, piv]] = A[[piv, linha]]
        inv = pow(int(A[linha, col]), p - 2, p)
        A[linha] = (A[linha] * inv) % p
        abaixo = A[linha + 1:, col].copy()
        nzb = np.nonzero(abaixo)[0]
        if nzb.size:
            idx = linha + 1 + nzb
            A[idx] = (A[idx] - np.outer(abaixo[nzb], A[linha])) % p
        pivos.append(col)
        linha += 1
    return linha, pivos


def decide(linhas, ncol, j0, p, semente):
    """linhas: dict chave -> {coluna: valor}. Coluna j0 vai para o fim.
    Devolve (posto, determinado): determinado <=> coluna j0 vira pivo."""
    ordem = [j for j in range(ncol) if j != j0] + [j0]
    nova = {j: i for i, j in enumerate(ordem)}
    rng = np.random.default_rng(semente)
    chaves = list(linhas.keys())
    nl = len(chaves)
    r = min(nl, ncol) + 20
    A = np.zeros((r, ncol), dtype=np.float64)
    BL = 3000
    for c0 in range(0, nl, BL):
        bloco = chaves[c0:c0 + BL]
        M = np.zeros((len(bloco), ncol), dtype=np.float64)
        for i, k in enumerate(bloco):
            for j, v in linhas[k].items():
                M[i, nova[j]] = v % p
        R = rng.integers(0, p, size=(r, len(bloco))).astype(np.float64)
        A = np.fmod(A + R @ M, p)  # exato: tudo < 2^53
    A = A.astype(np.int64) % p
    posto, pivos = posto_mod_p(A, p)
    return posto, (ncol - 1) in pivos


# ---------------------------------------------------------------- 2 dimensoes

def monta_2d(n, t, w, conv, sem_total=False, filtro_pequenos=False):
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    lados = list(particoes(n, ok=ok))
    if filtro_pequenos and t >= 1 and w >= t:
        # Pre-filtro exato (acrescentado depois da 1a rodada, que pulou t = 6 por tamanho):
        # partes < t somando >= t tem soma parcial em [t, 2t-2] contido em [t, t+w] => visivel.
        lados = [a for a in lados if sum(p for p in a if p < t) <= t - 1]
    if len(lados) ** 2 > 40 * TETO_COLUNAS:
        return None
    inv = [(a, b) for a in lados for b in lados if not visivel(a + b, t, w)]
    if len(inv) > TETO_COLUNAS:
        return None
    col = {P: j for j, P in enumerate(inv)}
    linhas = defaultdict(dict)
    for j, (a, b) in enumerate(inv):
        sa = list(submulticonjuntos(a))
        sb = list(submulticonjuntos(b))
        for S, Na in sa:
            sS = sum(S)
            for T, Nb in sb:
                tot = sS + sum(T)
                if tot < n or (conv == 'frouxo' and tot == n):
                    if sem_total and not S and not T:
                        continue
                    linhas[(S, T)][j] = Na * Nb
    gemeo = ((n,), (n,))
    j0 = col.get(gemeo)  # None se (n|n) for visivel
    if conv == 'estrito':
        R2 = [P for P in inv if max(P[0]) + max(P[1]) <= n]
    else:
        R2 = [P for P in inv if max(P[0]) + max(P[1]) < n]
    return inv, linhas, j0, R2


def roda_2d(n, t, w, conv, sem_total=False, filtro_pequenos=False):
    t0 = time.time()
    m = monta_2d(n, t, w, conv, sem_total, filtro_pequenos)
    if m is None:
        return dict(n=n, t=t, w=w, conv=conv, status='nao rodado (tamanho)')
    inv, linhas, j0, R2 = m
    if j0 is None:
        return dict(n=n, t=t, w=w, conv=conv, ncol=len(inv), R2=len(R2),
                    status='(n|n) visivel: Tipo II no ponto balanceado')
    res = []
    for k, p in enumerate(PRIMOS):
        res.append(decide(linhas, len(inv), j0, p, semente=1000 + k))
    postos = [r[0] for r in res]
    dets = [r[1] for r in res]
    status = 'determinado' if all(dets) else ('NAO determinado' if not any(dets) else 'PRIMOS DISCORDAM')
    return dict(n=n, t=t, w=w, conv=conv, ncol=len(inv), nlin=len(linhas), R2=len(R2),
                posto=postos, nulidade=len(inv) - postos[0], status=status,
                exemplo_R2=(R2[0] if R2 else None), seg=round(time.time() - t0, 2))


# ---------------------------------------------------------------- 1 dimensao (controle)

def roda_1d(K, t, w, sem_total=False):
    """Nivel K/2 (K impar: sem empates). Testes D com 2*soma(D) < K."""
    t0 = time.time()
    ok = lambda k: not (max(t, 1) <= k <= t + w)
    inv = [P for P in particoes(K, ok=ok) if not visivel(P, t, w)]
    if len(inv) > TETO_COLUNAS:
        return dict(K=K, t=t, w=w, status='nao rodado (tamanho)')
    col = {P: j for j, P in enumerate(inv)}
    linhas = defaultdict(dict)
    for j, P in enumerate(inv):
        for D, N in submulticonjuntos(P):
            if 2 * sum(D) < K:
                if sem_total and not D:
                    continue
                linhas[D][j] = N
    j0 = col.get((K,))
    R = [P for P in inv if 2 * (K - max(P)) >= K]  # teste P - max(P) fora do nivel
    if j0 is None:
        return dict(K=K, t=t, w=w, status='(K) visivel')
    res = [decide(linhas, len(inv), j0, p, semente=2000 + k) for k, p in enumerate(PRIMOS)]
    dets = [r[1] for r in res]
    status = 'determinado' if all(dets) else ('NAO determinado' if not any(dets) else 'PRIMOS DISCORDAM')
    return dict(K=K, t=t, w=w, ncol=len(inv), nlin=len(linhas), R=len(R),
                posto=[r[0] for r in res], status=status, exemplo_R=(R[0] if R else None),
                seg=round(time.time() - t0, 2))


def fmt(d):
    return '  '.join(f'{k}={v}' for k, v in d.items())


def principal():
    modo = sys.argv[1] if len(sys.argv) > 1 else 'piloto'
    print(f'# q1_fm_bivariado.py modo={modo}  primos={PRIMOS}  teto={TETO_COLUNAS}')
    if modo == 'piloto':
        for args in [(13, 0, 2), (13, 0, 4), (13, 2, 3)]:
            for conv in ('estrito', 'frouxo'):
                print(fmt(roda_2d(*args, conv)))
        print(fmt(roda_1d(13, 0, 3)))
        print(fmt(roda_1d(13, 0, 5)))
    elif modo == 'controles':
        print('## P3: controle trivial, sem o teste total d = 1 (previsto: NAO determinado)')
        print(fmt(roda_1d(31, 0, 12, sem_total=True)))
        print(fmt(roda_2d(31, 3, 13, 'estrito', sem_total=True)))
        print('## P2: 1 dimensao, nivel K/2; previsto: determinado sse R = 0')
        for K in (25, 31):
            for t in (0, 3):
                for w in range(1, K):
                    r = roda_1d(K, t, w)
                    if 'R' in r:
                        ok = (r['status'] == 'determinado') == (r['R'] == 0)
                        r['bate_com_previsao'] = ok
                    print(fmt(r))
    elif modo == 'grade':
        for n in (25, 31):
            for t in (0, 2, 3, 4, 6):
                for w in range(max(t, 1), n + 1):
                    for conv in ('estrito', 'frouxo'):
                        r = roda_2d(n, t, w, conv)
                        if 'R2' in r and r['status'] in ('determinado', 'NAO determinado'):
                            r['P1_ok'] = not (r['R2'] == 0 and r['status'] != 'determinado')
                        print(fmt(r), flush=True)
    elif modo == 'grade_t6':
        # Repeticao de t = 6 com o pre-filtro exato; tambem refaz t = 3 em n = 25 como controle
        # (tem de dar exatamente as mesmas linhas da 1a rodada, a menos do tempo).
        for n, t in ((25, 3), (25, 6), (31, 6)):
            for w in range(t, n + 1):
                for conv in ('estrito', 'frouxo'):
                    r = roda_2d(n, t, w, conv, filtro_pequenos=True)
                    if 'R2' in r and r['status'] in ('determinado', 'NAO determinado'):
                        r['P1_ok'] = not (r['R2'] == 0 and r['status'] != 'determinado')
                    print(fmt(r), flush=True)


def refaz_pulados(arq='q1_grade_saida.txt'):
    """Refaz, com o pre-filtro exato, os casos com t >= 1 que a 1a rodada pulou por tamanho."""
    import re
    print('# refaz_pulados: casos com t >= 1 marcados "nao rodado (tamanho)" em ' + arq)
    for ln in open(arq, encoding='utf-8'):
        if ln.startswith('n=') and 'nao rodado' in ln:
            d = dict(re.findall(r'(\w+)=(\S+)', ln))
            n, t, w, conv = int(d['n']), int(d['t']), int(d['w']), d['conv']
            if t >= 1 and w >= t:
                r = roda_2d(n, t, w, conv, filtro_pequenos=True)
                if 'R2' in r and r['status'] in ('determinado', 'NAO determinado'):
                    r['P1_ok'] = not (r['R2'] == 0 and r['status'] != 'determinado')
                print(fmt(r), flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'refaz_pulados':
        refaz_pulados()
        sys.exit(0)
    principal()
