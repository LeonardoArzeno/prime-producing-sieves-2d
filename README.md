# Optimal Two-Dimensional Prime-Producing Sieves on Balanced Products

**Author:** Leonardo Arzeno ([ORCID: 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Version:** `v1.1.1` (December 20, 2026)  
**Preprint:** [`paper/prime_producing_sieves_2d.pdf`](paper/prime_producing_sieves_2d.pdf) (23 pages; LaTeX source [`paper/prime_producing_sieves_2d.tex`](paper/prime_producing_sieves_2d.tex))  
**MSC 2020:** Primary 11N35, 11N05; Secondary 11N36, 11P32

**Zenodo:** all versions [10.5281/zenodo.25437820](https://doi.org/10.5281/zenodo.25437820) · version `v1.1.1` [10.5281/zenodo.25455846](https://doi.org/10.5281/zenodo.25455846) ([record](https://zenodo.org/records/25455846)) · version `v1.1.0` [10.5281/zenodo.25453177](https://doi.org/10.5281/zenodo.25453177) · version `v1.0.0` [10.5281/zenodo.25437821](https://doi.org/10.5281/zenodo.25437821).

| Zenodo file | Size (bytes) | md5 | Version |
| --- | --- | --- | --- |
| `prime_producing_sieves_2d.pdf` | 710563 | `b59b84797640cca3cd3fab46dd4eea4c` | `v1.1.1` |
| `prime_producing_sieves_2d.tex` | 106716 | `7ef2451faae6bd166bbe453290aae25f` | `v1.1.1` |
| `prime_producing_sieves_2d_v1.1.1.zip` | 709933 | `415641f11e91bcac1c66e821dbea6af2` | `v1.1.1` (`git archive` of `1de0fce`) |
| `prime_producing_sieves_2d.pdf` | 708484 | `d5ec70e3b6816c1fd65665eee48bb627` | `v1.1.0` |
| `prime_producing_sieves_2d.tex` | 106512 | `a8aea664f60d121907c614e7460f97e4` | `v1.1.0` |
| `prime_producing_sieves_2d_v1.1.0.zip` | 708478 | `3f6d197eb55a8e1a2a0ab676bad17a00` | `v1.1.0` (`git archive` of `d99390e`) |
| `prime_producing_sieves_2d.pdf` | 698291 | `2950e4ff0b6318aa74b747636afd380d` | `v1.0.0` |
| `prime_producing_sieves_2d.tex` | 101704 | `5a52be2cd17c2001303999216ffd4ee8` | `v1.0.0` |
| `prime_producing_sieves_2d_v1.0.0.zip` | 692175 | `6a882731bcfe8932af80ecd77c5524bc` | `v1.0.0` (`git archive` of [`c777c181cca8`](https://github.com/LeonardoArzeno/prime-producing-sieves-2d/tree/c777c181cca888f06b76b3791808c4c98d723a96)) |

## Overview

This repository accompanies the preprint *"Optimal Two-Dimensional Prime-Producing Sieves on Balanced Products: Exact Continuum Constants, Univariate Collapse, and Shifted Divisor Convolutions"*, extending the prime-producing sieve framework of Ford and Maynard (`arXiv:2407.14368`, 2024) to two-dimensional sequences supported on balanced products $n = uv$ with $u, v \in (Y, (1+\delta)Y]$ ($x = Y^2$), Type I level $\gamma = 1/2$, and Type II range $[x^\theta, x^L]$ in the regime $1/6 < L < 1/4$ and $0 < \theta \le L/2$.

### Main results

1. **Exact 2D continuum constant and univariate collapse (Theorem 1.1):** For dense balanced-product sequences,
   $$C^-_{\mathrm{2D}}(\theta, L - \theta) = C^-_{\mathrm{bd,2D}}(\theta, L - \theta) = 1 - I_{\mathrm{2D}}(\theta, L) > 0, \qquad I_{\mathrm{2D}}(\theta, L) = \iint_{\substack{2L \le a,\, b \le 1/2 \\ a + b > 1 - 2\theta}} \frac{da\,db}{a(1-a)\,b(1-b)}.$$
   In particular, $I_{\mathrm{2D}}(\theta, L) = 32\theta^2 + \frac{512}{3}\theta^4 + O(\theta^6)$ smoothly as $\theta \to 0^+$, and $C^-_{\mathrm{2D}}(0.10, 0.10) = 1 - (\ln\frac{3}{2})^2 = 0.835598\ldots$. The optimal lower bound is achieved by an explicit 3-term *univariate* weight $H_3(n)$ supported entirely in $G_1$ ($G_2 = \emptyset$), showing that bivariate Type I information ($d_1 \mid u,\, d_2 \mid v$) yields zero gain over univariate Type I information ($d \mid uv$) in this range. The matching upper bound is proved via an explicit bounded primal sequence built from the exponential smooth-prime kernel $\chi(s) = 1 - e^{-s}$, whose Laplace transform yields closed-form densities $\omega_\chi \equiv 1$, $\rho_\chi(t) = e^{-t}$, and $\Phi_\chi \equiv 1$ without Volterra equations or overshoot.

2. **Sparse failure of unrestricted Type II and exact shifted-divisor upgrade on $\{X^2 - 1\}$ (Proposition 1.1, Theorem 1.2, Proposition 2.5):** Unrestricted $(\mathrm{II}_{\theta, L})$ for arbitrary divisor-bounded coefficients is proved *false* on sparse sets of cardinality $x^{1-c}$ when $L < c$ (in particular $\{X^2 - 1\}$, $c = 1/2$, consistent with Ford–Maynard §2.4, Footnote 2). Formulating the reduction precisely in terms of the *structured* bilinear hypothesis $(\mathrm{II}^{\mathrm{struct}}_{\theta, L})$ (with logarithmic twist height $|t| \le (\log x)^{C_2}$ and smoothed Mellin separation from Ford–Maynard Lemma 7.10) and constructing a diagonal-band comparison sequence $b_{u,v}$ on $|v - u| \le Y/(\log Y)^{C_1}$, we prove that the shifted divisor input $(\mathrm{D}_\theta)$ holds *unconditionally* on $\{X^2 - 1\}$ for every $\theta < 1/7$ (covering $0 < \theta \le L/2 < 1/8$) with an explicit matching degree-2 main-term polynomial $P_{d_1, d_2}(\log t)$ and power-saving error term. Under $(\mathrm{II}^{\mathrm{struct}}_{\theta, L})$, the 2-term univariate weight $H_\tau(n)$ eliminates the deficit $I_{\mathrm{2D}}(\theta, L)$ completely and gives the exact asymptotic.

3. **Bilinear obstruction diagnostic (Proposition 1.3, strengthened in `v1.1.0`, corrected in `v1.1.1`):** Isolates the $L^2$ variance $V(Y; N)$ of dilated twin primes $(q, qn + 2)$ ($n$ odd), the exact dilation operator norm $\|T_{Q,N}\|^2 \sim Q \log Q$ ($Q \ge 2N$), support-restricted Bessel sharpening on $\mathcal{E}_{Q,N}$ (cutting a full $\log Q$ factor, `179.29 -> 4.64` at $Y=120{,}000$), Vaughan Type II identification with the four-variable determinant-$2$ locus $ab - qp_0 = 2$ weighted by the truncated M\"obius coefficient $c_a = -\sum_{d\mid a,\, d\le U}\mu(d)$, and parity saturation under Selberg's upper bound sieve.

> **Scope and transparency:** This work is strictly a sieve-theoretic and conditional reduction result and makes no unconditional claim toward the Twin Prime Conjecture. The proofs, numerical verification scripts, and manuscript text were developed with AI assistance and have not yet undergone independent human refereeing.

## Reproducible Verification Suite (`scripts/`)

All numerical checks and tables in Section 6 are self-contained inside `scripts/` (Python 3.10+, `numpy`, `scipy`):

| Script | Purpose | Archived output |
| --- | --- | --- |
| `q1_fm_bivariado.py` | Shared partition/visibility library for the discrete 2D Ford–Maynard model | *(imported module)* |
| `q1b_cota_inferior.py` | Shared LP builder and 1D Dickman/Buchstab density helpers | *(imported module)* |
| `q1b_dual_e_controles.py` | Table 1 (2D LP optima vs. 1D strict & loose controls) | `q1b_dual_e_controles_saida.txt` |
| `verifica_teorema_continuo_2d.py` | Continuum $1 - I_{\mathrm{2D}}(\theta, L)$, dual $H_3$ collapse, and $H_\tau$ check | `verifica_teorema_continuo_2d_saida.txt` |
| `analise_conicas_e_visiveis.py` | Dilated twin variance $V(Y; N)$ and dilation operator norm $\|T_{Q,N}\|^2$ | `analise_conicas_e_visiveis_saida.txt` |
| `verifica_primal_e_reducao_2d.py` | Linnik identities (Lem. 4.1), exponential kernel (Lem. 4.2), primal convergence, Case A/B partition & $\mu_{\le Z}\tau$ splitting (Table 2) | `verifica_primal_e_reducao_2d_saida.txt` |
| `verifica_faixa_e_polinomio_v3.py` | Diagonal-band comparison sequence $b_{u,v}$ on $\mathcal{B}_{H_0}(2000, 0.5)$ and explicit polynomial $2\int_1^T P_{d_1,d_2}(\log t)\,dt$ at $T = 200{,}000$ | `verifica_faixa_e_polinomio_v3_saida.txt` |
| `verifica_suporte_vaughan_TQN.py` | Support-restricted Bessel sharpening on $\mathcal{E}_{Q,N}$, sub-Poisson $V_{\mathrm{off}} < 0$, and structured linear sum $L(t)$ at $Y = 120{,}000$ (`v1.1.0`) | `verifica_suporte_vaughan_TQN_saida.txt` |

### Running the scripts

```bash
cd scripts
python verifica_faixa_e_polinomio_v3.py
python verifica_primal_e_reducao_2d.py
python verifica_teorema_continuo_2d.py
python analise_conicas_e_visiveis.py
python q1b_dual_e_controles.py
```

### Rebuilding the PDF

```bash
cd paper
pdflatex -interaction=nonstopmode prime_producing_sieves_2d.tex
pdflatex -interaction=nonstopmode prime_producing_sieves_2d.tex
pdflatex -interaction=nonstopmode prime_producing_sieves_2d.tex
```

## License

Manuscript files under `paper/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scripts under `scripts/` are licensed under the MIT License (see [`LICENSE`](LICENSE)).
