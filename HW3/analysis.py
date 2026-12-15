# %% [markdown]
# # Homework 3: Survival Analysis & CLV (Telco churn)
# End-to-end pipeline: data prep → parametric AFT models → model comparison → feature selection → CLV → segments → retention budget.

# %%
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from autograd import numpy as anp
from lifelines import (KaplanMeierFitter, WeibullAFTFitter, LogNormalAFTFitter,
                       LogLogisticAFTFitter, GeneralizedGammaRegressionFitter)
from lifelines.fitters import ParametricRegressionFitter
from lifelines.utils import concordance_index
import os
os.makedirs("figures", exist_ok=True); os.makedirs("outputs", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
pd.set_option("display.width", 200, "display.max_columns", 30)

# %% [markdown]
# ## 1. Data preparation
# * `tenure` = duration (months), `churn == Yes` = event; non-churners are right-censored.
# * `income` is heavily right-skewed (max 1,668K vs median 47K) → `log(income)`.
# * Categorical variables are dummy-encoded with explicit reference levels (Zone 1, *Did not complete high school*, *Basic service*, ...).

# %%
raw = pd.read_csv("data/telco.csv")
print(raw.shape, "| missing values:", int(raw.isna().sum().sum()), "| min tenure:", raw.tenure.min())
print(raw.churn.value_counts(normalize=True).round(3).to_dict())
raw.describe(include="all").T

# %%
df = raw.copy()
df["event"] = (df.churn == "Yes").astype(int)
df["log_income"] = np.log(df.income)
levels = {
    "region":  ["Zone 1", "Zone 2", "Zone 3"],
    "marital": ["Married", "Unmarried"],
    "ed":      ["Did not complete high school", "High school degree", "Some college",
                "College degree", "Post-undergraduate degree"],
    "retire":  ["No", "Yes"], "gender": ["Female", "Male"], "voice": ["No", "Yes"],
    "internet": ["No", "Yes"], "forward": ["No", "Yes"],
    "custcat": ["Basic service", "E-service", "Plus service", "Total service"],
}
cat_cols = list(levels)
for c, l in levels.items():
    df[c] = pd.Categorical(df[c], categories=l)
X = pd.get_dummies(df[["age", "address", "log_income"] + cat_cols], drop_first=True, dtype=float)
X.columns = [c.replace(" ", "_") for c in X.columns]
D = pd.concat([X, df[["tenure", "event"]]], axis=1)
# map dummy -> original variable (used for variable-level selection)
var_of = {col: next((c for c in cat_cols if col.startswith(c + "_")), col) for col in X.columns}
print(list(X.columns))

# %% [markdown]
# ## 2. Parametric AFT models (all available distributions)
# `lifelines` ships Weibull, Log-Normal and Log-Logistic AFT fitters and a Generalized Gamma regression fitter.
# Exponential AFT is not shipped, so it is implemented as a custom regression fitter (Weibull with shape fixed to 1).
# Generalized Gamma nests Weibull, Exponential and Log-Normal.

# %%
class ExponentialAFTFitter(ParametricRegressionFitter):
    _fitted_parameter_names = ["lambda_"]
    def _cumulative_hazard(self, params, T, Xs):
        return T / anp.exp(anp.dot(Xs["lambda_"], params["lambda_"]))

def fit_models(cols, data=D):
    d = data[cols + ["tenure", "event"]].copy(); d["Intercept"] = 1.0
    reg_cols = cols + ["Intercept"]
    models = {
        "Exponential": ExponentialAFTFitter().fit(d, "tenure", "event", regressors={"lambda_": reg_cols}),
        "Weibull": WeibullAFTFitter().fit(d.drop(columns="Intercept"), "tenure", "event"),
        "LogNormal": LogNormalAFTFitter().fit(d.drop(columns="Intercept"), "tenure", "event"),
        "LogLogistic": LogLogisticAFTFitter().fit(d.drop(columns="Intercept"), "tenure", "event"),
        "GeneralizedGamma": GeneralizedGammaRegressionFitter().fit(
            d, "tenure", "event", regressors={"mu_": reg_cols, "sigma_": ["Intercept"], "lambda_": ["Intercept"]}),
    }
    return models

def n_params(m): return len(m.params_)

all_cols = list(X.columns)
models = fit_models(all_cols)

# %% [markdown]
# ## 3. Model comparison

# %%
n = len(D); rows = []
grid = np.arange(0, 73)
km = KaplanMeierFitter().fit(D.tenure, D.event)
km_s = km.survival_function_at_times(grid[1:]).values

def surv_matrix(m, data, cols, times):
    d = data[cols].copy(); d["Intercept"] = 1.0
    try:  S = m.predict_survival_function(d[cols], times=times)
    except Exception: S = m.predict_survival_function(d, times=times)
    return S.values.T   # (n_customers, n_times)

surv_all = {}
for name, m in models.items():
    k = n_params(m); ll = m.log_likelihood_
    S = surv_matrix(m, D, all_cols, grid[1:]); surv_all[name] = S
    c = concordance_index(D.tenure, S.sum(1), D.event)   # higher expected lifetime = lower risk
    rows.append({"model": name, "n_params": k, "log_lik": ll, "AIC": -2*ll + 2*k, "BIC": -2*ll + k*np.log(n),
                 "C-index": c, "RMSE vs KM": np.sqrt(np.mean((S.mean(0) - km_s)**2))})
comp = pd.DataFrame(rows).set_index("model").sort_values("AIC")
comp["ΔAIC"] = comp.AIC - comp.AIC.min(); comp["ΔBIC"] = comp.BIC - comp.BIC.min()
comp.round(4).to_csv("outputs/model_comparison.csv"); comp.round(3)

# %% [markdown]
# ### All survival curves in one plot
# Population-average predicted survival of every model vs. the non-parametric Kaplan–Meier estimate.

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
km.plot_survival_function(ax=ax, color="black", lw=2.5, label="Kaplan-Meier", ci_alpha=.12)
styles = dict(zip(models, ["-", "--", "-.", ":", (0, (5, 1))]))
for name in models:
    ax.plot(grid[1:], surv_all[name].mean(0), ls=styles[name], lw=2, label=name)
ax.set(xlabel="Tenure (months)", ylabel="Survival probability S(t)", title="Average predicted survival: all AFT models vs Kaplan-Meier", ylim=(.4, 1.01))
ax.legend(); fig.tight_layout(); fig.savefig("figures/01_all_survival_curves.png"); plt.show()

# %% [markdown]
# ### Choosing a model as a decision maker
# Statistical fit is only one input. We also weigh: (i) hazard shape plausibility, (ii) parsimony (Generalized Gamma adds 2 shape parameters for little gain),
# (iii) interpretability for business stakeholders, (iv) stability of extrapolation beyond the observed 72 months (CLV needs it) and (v) agreement with KM.

# %%
print("Lowest AIC / BIC:", comp.AIC.idxmin(), "/", comp.BIC.idxmin())
FINAL_MODEL = "LogNormal"   # decision rationale in the markdown below
print("Selected model:", FINAL_MODEL)

# %% [markdown]
# ## 4. Feature selection (variable-level backward elimination, α = 0.05)
# A categorical variable is kept if at least one of its dummies is significant.

# %%
FitterCls = {"Weibull": WeibullAFTFitter, "LogNormal": LogNormalAFTFitter, "LogLogistic": LogLogisticAFTFitter}[FINAL_MODEL]
def fit_one(cols):
    return FitterCls().fit(D[cols + ["tenure", "event"]], "tenure", "event")

cols = all_cols[:]
while True:
    m = fit_one(cols)
    p = m.summary.xs(m.summary.index.get_level_values(0)[0]).p.drop("Intercept", errors="ignore")   # location-parameter p-values
    pv = p.groupby(lambda c: var_of[c]).min()
    worst = pv.idxmax()
    if pv.max() < 0.05: break
    print(f"drop {worst} (min p = {pv.max():.3f})")
    cols = [c for c in cols if var_of[c] != worst]
final_cols = cols; final = fit_one(final_cols)
print("kept:", sorted({var_of[c] for c in final_cols}))
summ = final.summary.reset_index()
summ["time_ratio"] = np.exp(summ["coef"]); summ["pct_change_in_lifetime"] = (summ.time_ratio - 1) * 100
summ.loc[summ.param != summ.param.iloc[0], ["time_ratio", "pct_change_in_lifetime"]] = np.nan   # scale parameter: sigma = exp(coef)
summ.round(4).to_csv("outputs/final_model_summary.csv", index=False)
summ[["param", "covariate", "coef", "time_ratio", "pct_change_in_lifetime", "p"]].round(4)

# %%
full = FitterCls().fit(D, "tenure", "event")
cmp2 = pd.DataFrame({"AIC": [full.AIC_, final.AIC_], "BIC": [-2*full.log_likelihood_ + len(full.params_)*np.log(n), -2*final.log_likelihood_ + len(final.params_)*np.log(n)],
                     "C-index": [full.concordance_index_, final.concordance_index_], "n_params": [len(full.params_), len(final.params_)]}, index=["full", "final"])
cmp2.round(3)

# %%
s = summ[(summ.covariate != "Intercept") & (summ.param == summ.param.iloc[0])].sort_values("coef")
fig, ax = plt.subplots(figsize=(8, 5))
lo, hi = np.exp(s["coef lower 95%"]), np.exp(s["coef upper 95%"]); tr = s.time_ratio
ax.errorbar(tr, range(len(s)), xerr=[tr - lo, hi - tr], fmt="o", color="#1f6feb", capsize=3)
ax.axvline(1, color="red", ls="--"); ax.set_yticks(range(len(s))); ax.set_yticklabels(s.covariate)
ax.set(xlabel="Time ratio exp(coef)  (<1 shorter lifetime / higher churn risk)", title=f"Final {FINAL_MODEL} AFT model: time ratios (95% CI)")
fig.tight_layout(); fig.savefig("figures/02_time_ratios.png"); plt.show()

# %% [markdown]
# ## 5. Customer Lifetime Value
# For every customer *i* with monthly margin *MM_i*, monthly discount rate *r* and horizon *H* months:
#
# **CLV_i = Σ_{m=1..H} MM_i · S_i(m) / (1+r)^m**   (slides logic, measured from the start of the relationship)
#
# For currently **active** customers (churn = No) with tenure *t₀* we also compute the **remaining CLV** conditional on having survived to *t₀*:
# **CLV_rem_i = Σ_{m=1..H} MM_i · [S_i(t₀+m) / S_i(t₀)] / (1+r)^m**, and the 12-month churn probability **p12_i = 1 − S_i(t₀+12)/S_i(t₀)**.
#
# **Assumptions (the dataset has no revenue column – edit below if you have real margins):** monthly margin by plan:
# Basic 30, E-service 50, Plus 70, Total 100 (currency units); annual discount rate 10 %; horizon H = 36 months.

# %%
MARGIN = {"Basic service": 30, "E-service": 50, "Plus service": 70, "Total service": 100}
ANNUAL_DISC, H = 0.10, 36
r = (1 + ANNUAL_DISC) ** (1 / 12) - 1
df["MM"] = df.custcat.astype(str).map(MARGIN)

def S_at(model, cols, times_per_cust):
    """Survival of each customer at customer-specific time vectors (n x k)."""
    out = np.empty(times_per_cust.shape)
    uniq = np.unique(times_per_cust)
    Sg = model.predict_survival_function(D[cols], times=uniq).values.T      # (n, len(uniq))
    idx = np.searchsorted(uniq, times_per_cust)
    return np.take_along_axis(Sg, idx, axis=1)

months = np.arange(1, H + 1)
disc = (1 + r) ** -months
S_from0 = S_at(final, final_cols, np.tile(months, (n, 1)))
df["CLV"] = (df.MM.values[:, None] * S_from0 * disc).sum(1)

t0 = D.tenure.values[:, None]
S_t0 = S_at(final, final_cols, t0)
S_cond = S_at(final, final_cols, t0 + months) / S_t0
df["CLV_remaining"] = (df.MM.values[:, None] * S_cond * disc).sum(1)
df["p12"] = 1 - S_at(final, final_cols, t0 + 12)[:, 0] / S_t0[:, 0]
df["exp_lifetime_remaining_36m"] = S_cond.sum(1)
active = df[df.event == 0].copy()
print(f"CLV (from start): mean {df.CLV.mean():.0f}, median {df.CLV.median():.0f}")
print(f"Active customers: {len(active)}, mean remaining CLV {active.CLV_remaining.mean():.0f}, mean p12 {active.p12.mean():.3f}")
df.drop(columns=["event"]).to_csv("outputs/customer_clv.csv", index=False)
df[["CLV", "CLV_remaining", "p12"]].describe().round(2)

# %% [markdown]
# ## 6. CLV across segments

# %%
df["age_group"] = pd.cut(df.age, [0, 30, 45, 60, 120], labels=["<=30", "31-45", "46-60", "60+"])
df["income_group"] = pd.qcut(df.income, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
df["tenure_group"] = pd.cut(df.tenure, [0, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
active = df[df.event == 0]
def seg(col, data=df):
    g = data.groupby(col, observed=True)
    return pd.DataFrame({"n": g.size(), "mean_CLV": g.CLV.mean(), "mean_CLV_remaining": g.CLV_remaining.mean(),
                         "mean_p12": g.p12.mean(), "churn_rate_obs": g.event.mean()}).round(3)
seg_vars = ["custcat", "region", "marital", "ed", "internet", "voice", "forward", "retire", "gender", "age_group", "income_group", "tenure_group"]
seg_tables = {c: seg(c) for c in seg_vars}
pd.concat(seg_tables, names=["segment", "level"]).to_csv("outputs/clv_by_segment.csv")
for c in ["custcat", "region", "internet", "age_group", "income_group", "marital", "ed"]:
    print(f"\n--- {c}"); print(seg_tables[c])

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.ravel(), ["custcat", "internet", "age_group", "income_group", "marital", "ed"]):
    t = seg_tables[c]; ax.bar(t.index.astype(str), t.mean_CLV, color="#1f6feb"); ax.set_title(f"Mean CLV by {c}")
    ax.tick_params(axis="x", rotation=25)
fig.tight_layout(); fig.savefig("figures/03_clv_by_segment.png"); plt.show()

# %% [markdown]
# ### Value vs. risk map (active customers)
# *Valuable* = remaining CLV in the top quartile of active customers. *At risk* = 12-month churn probability ≥ 20 %.

# %%
q_val = active.CLV_remaining.quantile(.75); AT_RISK = 0.20
active = active.assign(valuable=active.CLV_remaining >= q_val, at_risk=active.p12 >= AT_RISK)
active["quadrant"] = np.select(
    [active.valuable & active.at_risk, active.valuable & ~active.at_risk, ~active.valuable & active.at_risk],
    ["Valuable & at risk (PRIORITY)", "Valuable & safe (protect)", "Low value & at risk (cheap actions)"], "Low value & safe (monitor)")
print(active.quadrant.value_counts())
fig, ax = plt.subplots(figsize=(8, 5.5))
cm = {"Valuable & at risk (PRIORITY)": "red", "Valuable & safe (protect)": "green", "Low value & at risk (cheap actions)": "orange", "Low value & safe (monitor)": "grey"}
for q, g in active.groupby("quadrant"): ax.scatter(g.p12, g.CLV_remaining, s=14, alpha=.6, c=cm[q], label=q)
ax.axvline(AT_RISK, ls="--", c="k"); ax.axhline(q_val, ls="--", c="k")
ax.set(xlabel="12-month churn probability", ylabel="Remaining CLV (36m, discounted)", title="Value vs. risk of active subscribers"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/04_value_risk.png"); plt.show()

prof_cols = ["custcat", "internet", "marital", "region", "age_group", "income_group", "tenure_group", "retire", "ed"]
print("\nProfile of valuable customers vs rest of active base (share, %):")
for c in prof_cols:
    t = pd.concat([active[active.valuable][c].value_counts(normalize=True).rename("valuable"),
                   active[~active.valuable][c].value_counts(normalize=True).rename("others")], axis=1) * 100
    print(t.round(1), "\n")

# %% [markdown]
# ## 7. Annual retention budget
# Population = the 726 active subscribers in the data. For each: probability of churning within 12 months (p12) and remaining CLV.
# * **Expected churners in 12 months** = Σ p12
# * **Value at risk** = Σ p12 · CLV_remaining (expected value lost to churn within the year)
# * Target = **at-risk** subscribers (p12 ≥ 20 %). A campaign saves a targeted churner with probability **s = 30 %** (assumption).
# * **Break-even budget** = s · Σ_{targeted} p12 · CLV_remaining (spending more than the value saved destroys value).
# * **Recommended budget** = 50 % of break-even (aims at ≈ 2:1 return), allocated per customer proportionally to p12·CLV.

# %%
SUCCESS = 0.30
tgt = active[active.at_risk]
summary = {
    "active_subscribers": len(active),
    "expected_churners_12m": active.p12.sum(),
    "at_risk_subscribers(p12>=20%)": len(tgt),
    "value_at_risk_all": (active.p12 * active.CLV_remaining).sum(),
    "value_at_risk_targeted": (tgt.p12 * tgt.CLV_remaining).sum(),
    "break_even_budget": SUCCESS * (tgt.p12 * tgt.CLV_remaining).sum(),
}
summary["recommended_budget"] = 0.5 * summary["break_even_budget"]
summary["budget_per_targeted_customer"] = summary["recommended_budget"] / len(tgt)
summary["budget_as_pct_of_remaining_CLV_base"] = 100 * summary["recommended_budget"] / active.CLV_remaining.sum()
bud = pd.Series(summary).round(2); bud.to_csv("outputs/retention_budget.csv", header=["value"]); print(bud)
prio = active[active.quadrant.str.startswith("Valuable & at risk")]
print("\nPriority group:", len(prio), "customers; value at risk:", round((prio.p12*prio.CLV_remaining).sum()))
print(tgt.groupby("custcat", observed=True).agg(n=("p12", "size"), mean_p12=("p12", "mean"), value_at_risk=("CLV_remaining", lambda s: (s * tgt.loc[s.index, "p12"]).sum())).round(2))
active.to_csv("outputs/active_customers_scored.csv", index=False)

# %% [markdown]
# ### Sensitivity of the budget to assumptions

# %%
sens = []
for thr in [0.10, 0.20, 0.30]:
    for s_ in [0.2, 0.3, 0.4]:
        t = active[active.p12 >= thr]; be = s_ * (t.p12 * t.CLV_remaining).sum()
        sens.append({"risk threshold": thr, "success rate": s_, "targeted": len(t), "break-even": round(be), "recommended (50%)": round(be / 2)})
pd.DataFrame(sens)
