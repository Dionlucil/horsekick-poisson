import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
C=[]; md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip())); code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Horse kicks and the Poisson distribution: does the classic fit hold for all the data?

In 1898 Bortkiewicz tabulated soldiers killed by horse kicks in the Prussian army, 14 corps over 20 years (1875 to 1894). The textbook table uses 10 of the corps. This notebook refits it and then asks whether the other four change the story.

Data: `vcd::VonBort`, copy in `data/vonbort.csv`. The column `fisher` marks the 10 corps used in the usual table.

## Method
If deaths are rare independent events with a common rate, the count $Y$ in one corps-year is Poisson:
$$\Pr(Y=k)=\frac{e^{-\lambda}\lambda^k}{k!},\qquad \hat\lambda=\bar y,\qquad E[Y]=\mathrm{Var}(Y)=\lambda .$$
Checks: the dispersion index $D=\sum_i (y_i-\bar y)^2/\bar y \sim \chi^2_{n-1}$ approximately (verified by simulation, since counts are small), and a Poisson regression with corps and year effects,
$$\log\lambda_{ct}=\mu+\alpha_c+\gamma_t,$$
compared with smaller models by likelihood ratio.
""")
code(r"""
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import poisson, chi2
from scipy.optimize import minimize
os.makedirs("figures", exist_ok=True)
d = pd.read_csv("data/vonbort.csv")
def table(y):
    lam = y.mean(); obs = np.array([(y == k).sum() for k in range(4)] + [(y >= 4).sum()])
    exp = len(y) * np.r_[poisson.pmf(np.arange(4), lam), poisson.sf(3, lam)]
    return lam, obs, exp
for lab, y in [("10 corps (classic)", d[d.fisher == "yes"].deaths.to_numpy()), ("all 14 corps", d.deaths.to_numpy())]:
    lam, obs, exp = table(y)
    print(f"{lab}: corps-years {len(y)}, deaths {int(y.sum())}, lambda {lam:.3f}, variance {y.var(ddof=1):.3f}")
    print("  observed (0,1,2,3,4+):", obs.tolist()); print("  Poisson expected:     ", np.round(exp, 1).tolist())
""")
code(r"""
rng = np.random.default_rng(1898)
def dispersion(y, sims=20000):
    n, lam = len(y), y.mean(); D = ((y - lam) ** 2).sum() / lam
    S = rng.poisson(lam, (sims, n)); Ds = ((S - S.mean(1, keepdims=True)) ** 2).sum(1) / S.mean(1)
    return D, D / (n - 1), (Ds >= D).mean()
for lab, y in [("10 corps", d[d.fisher == "yes"].deaths.to_numpy()), ("all 14 corps", d.deaths.to_numpy())]:
    D, ratio, p = dispersion(y)
    print(f"{lab}: dispersion D = {D:.1f}, D/(n-1) = {ratio:.3f}, simulated p = {p:.3f}")
""")
code(r"""
y = d.deaths.to_numpy(float)
Zc = pd.get_dummies(d.corps, drop_first=True).to_numpy(float); Zy = pd.get_dummies(d.year, drop_first=True).to_numpy(float)
def fit(X):
    f = lambda b: (np.sum(np.exp(X @ b) - y * (X @ b)), X.T @ (np.exp(X @ b) - y))
    r = minimize(f, np.r_[np.log(y.mean()), np.zeros(X.shape[1] - 1)], jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
    return -r.fun
one = np.ones((len(y), 1))
ll = {"constant": fit(one), "corps": fit(np.c_[one, Zc]), "year": fit(np.c_[one, Zy]), "corps+year": fit(np.c_[one, Zc, Zy])}
for name, small, big, df in [("corps effect", "year", "corps+year", Zc.shape[1]), ("year effect", "corps", "corps+year", Zy.shape[1])]:
    G = 2 * (ll[big] - ll[small]); print(f"{name}: G = {G:.1f} on {df} df, p = {chi2.sf(G, df):.4f}")
rate = d.groupby("corps").deaths.mean().sort_values()
print("deaths per year by corps: lowest", rate.index[0], round(rate.iloc[0], 2), "| highest", rate.index[-1], round(rate.iloc[-1], 2))
by = d.groupby("year").deaths.sum()
print("deaths per year, all corps: min", int(by.min()), "in", int(by.idxmin()), "| max", int(by.max()), "in", int(by.idxmax()), "| mean", round(by.mean(), 1))
""")
code(r"""
lam, obs, exp = table(d[d.fisher == "yes"].deaths.to_numpy())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(5); ax[0].bar(x - .2, obs, .4, label="observed", color="#111b2e"); ax[0].bar(x + .2, exp, .4, label="Poisson", color="#e2552f")
ax[0].set_xticks(x); ax[0].set_xticklabels(["0", "1", "2", "3", "4+"]); ax[0].set_title("10 corps, 200 corps-years"); ax[0].legend()
ax[1].bar(by.index, by.values, color="#111b2e"); ax[1].set_title("All 14 corps: deaths per year")
plt.tight_layout(); plt.savefig("figures/poisson.png", dpi=140); plt.show()
""")
md("""
## Caveats
Small counts: the model cannot be told apart from alternatives that differ only in the tail. The 10-corps subset was chosen by Bortkiewicz to be comparable, so its good fit should not be read as evidence about all units. A year effect in this regression does not say why some years were worse. A good Poisson fit is consistent with independent rare events but does not prove it.
""")
nb=nbf.v4.new_notebook(cells=C); nbf.write(nb,"horsekick_poisson.ipynb")
