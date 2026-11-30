"""
Alternative distributional models for BTC: normal, Laplace, Cauchy, Student-t
Fitted by ML at daily and monthly frequency, Aug 2016 - Jun 2026.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "/home/claude/crypto_paper/data"
FIGS = "/home/claude/crypto_paper/figs"

# Monthly BTC returns (same construction as main analysis)
dfm = pd.read_csv(f"{DATA}/BTC_monthly.csv", parse_dates=["Date"]).sort_values("Date")
dfm = dfm[dfm["Date"] < "2026-07-01"]
rm = dfm.set_index(dfm["Date"].dt.to_period("M"))["Adjusted_close"].pct_change().dropna()
rm = rm[rm.index >= pd.Period("2016-08", "M")]

# Daily BTC returns
dfd = pd.read_csv(f"{DATA}/BTC_daily.csv", parse_dates=["Date"]).sort_values("Date")
rd = dfd.set_index("Date")["Adjusted_close"].pct_change().dropna()

def moments(x):
    jb = stats.jarque_bera(x)
    return {"n": int(len(x)), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)),
            "skew": float(stats.skew(x, bias=False)),
            "ex_kurt": float(stats.kurtosis(x, bias=False)),
            "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue),
            "min": float(np.min(x)), "max": float(np.max(x))}

def fit_all(x):
    x = np.asarray(x, float)
    n = len(x)
    out = {}
    # Normal: ML = sample mean, sd (ddof 0)
    mu, sd = x.mean(), x.std(ddof=0)
    ll = stats.norm.logpdf(x, mu, sd).sum()
    out["normal"] = {"params": {"mu": mu, "sigma": sd}, "k": 2, "ll": ll}
    # Laplace: ML = median, mean abs deviation from median
    m = np.median(x); b = np.mean(np.abs(x - m))
    ll = stats.laplace.logpdf(x, m, b).sum()
    out["laplace"] = {"params": {"mu": m, "b": b}, "k": 2, "ll": ll}
    # Cauchy: ML via scipy
    loc_c, sc_c = stats.cauchy.fit(x)
    ll = stats.cauchy.logpdf(x, loc_c, sc_c).sum()
    out["cauchy"] = {"params": {"x0": loc_c, "gamma": sc_c}, "k": 2, "ll": ll}
    # Student t: ML via scipy (df, loc, scale)
    nu, loc_t, sc_t = stats.t.fit(x)
    ll = stats.t.logpdf(x, nu, loc_t, sc_t).sum()
    out["student_t"] = {"params": {"nu": nu, "mu": loc_t, "sigma": sc_t}, "k": 3, "ll": ll}
    # AIC, BIC, KS for each
    dists = {"normal": (stats.norm, (mu, sd)),
             "laplace": (stats.laplace, (m, b)),
             "cauchy": (stats.cauchy, (loc_c, sc_c)),
             "student_t": (stats.t, (nu, loc_t, sc_t))}
    for name, (dist, prm) in dists.items():
        k = out[name]["k"]; ll = out[name]["ll"]
        out[name]["aic"] = 2 * k - 2 * ll
        out[name]["bic"] = k * np.log(n) - 2 * ll
        ks = stats.kstest(x, dist.cdf, args=prm)
        out[name]["ks_stat"] = float(ks.statistic); out[name]["ks_p"] = float(ks.pvalue)
        out[name]["ll"] = float(ll); out[name]["aic"] = float(out[name]["aic"]); out[name]["bic"] = float(out[name]["bic"])
        out[name]["params"] = {kk: float(vv) for kk, vv in out[name]["params"].items()}
    best = min(out, key=lambda d: out[d]["aic"])
    out["_best_aic"] = best
    return out

res = {
    "daily_moments": moments(rd.values),
    "monthly_moments": moments(rm.values),
    "daily_fits": fit_all(rd.values),
    "monthly_fits": fit_all(rm.values),
    "daily_span": [str(rd.index.min().date()), str(rd.index.max().date())],
}

# Tail check: empirical exceedance vs model beyond 4 sd (daily)
x = rd.values; mu, sd = x.mean(), x.std(ddof=0)
thr = 4 * sd
emp_exc = float(np.mean(np.abs(x - mu) > thr))
norm_exc = float(2 * stats.norm.sf(4))
nu = res["daily_fits"]["student_t"]["params"]["nu"]
sct = res["daily_fits"]["student_t"]["params"]["sigma"]
mut = res["daily_fits"]["student_t"]["params"]["mu"]
t_exc = float(stats.t.sf((mu + thr - mut) / sct, nu) + stats.t.cdf((mu - thr - mut) / sct, nu))
lp = res["daily_fits"]["laplace"]["params"]
l_exc = float(stats.laplace.sf(mu + thr, lp["mu"], lp["b"]) + stats.laplace.cdf(mu - thr, lp["mu"], lp["b"]))
cp = res["daily_fits"]["cauchy"]["params"]
c_exc = float(stats.cauchy.sf(mu + thr, cp["x0"], cp["gamma"]) + stats.cauchy.cdf(mu - thr, cp["x0"], cp["gamma"]))
res["tail_4sd"] = {"empirical": emp_exc, "normal": norm_exc, "laplace": l_exc,
                   "student_t": t_exc, "cauchy": c_exc,
                   "count_emp": int(np.sum(np.abs(x - mu) > thr)), "n": len(x)}

with open("/home/claude/crypto_paper/results_dist.json", "w") as f:
    json.dump(res, f, indent=1)

# ---------------- FIGURE: daily + monthly with 4 fitted curves, linear + log density ----------------
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "font.family": "DejaVu Sans"})

def draw(ax, x, fits, bins, grid, logscale, title):
    ax.hist(x, bins=bins, density=True, alpha=0.45, color="#B22222",
            edgecolor="white", linewidth=0.3, label="Empirical")
    f = fits
    ax.plot(grid, stats.norm.pdf(grid, f["normal"]["params"]["mu"], f["normal"]["params"]["sigma"]),
            color="#1f4e79", lw=1.9, label="Gaussian")
    ax.plot(grid, stats.laplace.pdf(grid, f["laplace"]["params"]["mu"], f["laplace"]["params"]["b"]),
            color="#548235", lw=1.9, label="Laplace")
    ax.plot(grid, stats.cauchy.pdf(grid, f["cauchy"]["params"]["x0"], f["cauchy"]["params"]["gamma"]),
            color="#bf8f00", lw=1.9, label="Cauchy")
    ax.plot(grid, stats.t.pdf(grid, f["student_t"]["params"]["nu"], f["student_t"]["params"]["mu"],
                              f["student_t"]["params"]["sigma"]),
            color="#7030A0", lw=1.9, ls="--", label=f"Student t (\u03bd={f['student_t']['params']['nu']:.1f})")
    if logscale:
        ax.set_yscale("log"); ax.set_ylim(1e-3, None)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Return"); ax.set_ylabel("Density" + (" (log)" if logscale else ""))
    ax.legend(fontsize=7.5)

fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6))
gd = np.linspace(-0.22, 0.22, 600)
bd = np.linspace(-0.22, 0.22, 80)
draw(axes[0, 0], rd.values, res["daily_fits"], bd, gd, False, "BTC daily returns, linear scale")
draw(axes[0, 1], rd.values, res["daily_fits"], bd, gd, True, "BTC daily returns, log density scale")
gm = np.linspace(-0.6, 0.85, 600)
bm = np.linspace(-0.6, 0.85, 30)
draw(axes[1, 0], rm.values, res["monthly_fits"], bm, gm, False, "BTC monthly returns, linear scale")
draw(axes[1, 1], rm.values, res["monthly_fits"], bm, gm, True, "BTC monthly returns, log density scale")
fig.suptitle("Bitcoin Return Densities with Fitted Gaussian, Laplace, Cauchy, and Student t Models", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{FIGS}/f7_dist_models.png"); plt.close(fig)

# ---------------- PRINT ----------------
print("DAILY moments:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res["daily_moments"].items()})
print("MONTHLY moments:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res["monthly_moments"].items()})
for freq in ["daily_fits", "monthly_fits"]:
    print(f"\n=== {freq} ===  best by AIC: {res[freq]['_best_aic']}")
    for d in ["normal", "laplace", "student_t", "cauchy"]:
        v = res[freq][d]
        print(f"{d:10s} ll={v['ll']:10.1f} AIC={v['aic']:10.1f} BIC={v['bic']:10.1f} "
              f"KS={v['ks_stat']:.4f} (p={v['ks_p']:.4f}) params={ {k: round(p,5) for k,p in v['params'].items()} }")
print("\nTail beyond 4 sigma (daily):", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res["tail_4sd"].items()})
