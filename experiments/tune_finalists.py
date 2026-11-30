"""Stage 2: tune finalists from run_experiments.py, test seed stability, and
bootstrap the walk-forward gain vs the current production model.

    python -m experiments.tune_finalists
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor

from experiments.run_experiments import FEATURE_SETS, HOLDOUT_START, ROOT, TARGETS, WF_MONTHS, build_frame, impute


class Hurdle(BaseEstimator, RegressorMixin):
    """E[change] = P(change) x size, both from random forests."""

    def __init__(self, clf_leaf=3, reg_leaf=3, max_features=1.0, seed=0, eps=1e-6):
        self.clf_leaf, self.reg_leaf, self.max_features, self.seed, self.eps = (
            clf_leaf, reg_leaf, max_features, seed, eps)

    def fit(self, X, y):
        y = np.asarray(y)
        changed = np.abs(y) > self.eps
        self.clf_ = RandomForestClassifier(n_estimators=300, min_samples_leaf=self.clf_leaf,
                                           random_state=self.seed, n_jobs=-1).fit(X, changed)
        self.reg_ = RandomForestRegressor(n_estimators=300, max_depth=15, min_samples_leaf=self.reg_leaf,
                                          max_features=self.max_features, random_state=self.seed,
                                          n_jobs=-1).fit(X[changed], y[changed])
        return self

    def predict(self, X):
        p = self.clf_.predict_proba(X)[:, list(self.clf_.classes_).index(True)]
        return p * self.reg_.predict(X)


class Average(BaseEstimator, RegressorMixin):
    def __init__(self, models=()):
        self.models = models

    def fit(self, X, y):
        self.fitted_ = [clone(m).fit(X, y) for m in self.models]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.fitted_], axis=0)


def gbr(n=300, lr=0.03, depth=3, seed=42):
    return impute(GradientBoostingRegressor(loss="huber", n_estimators=n, learning_rate=lr,
                                            max_depth=depth, subsample=0.8, random_state=seed))


def current_rf(seed=42):
    return RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=4,
                                 min_samples_split=10, random_state=seed, n_jobs=-1)


def predictions(df, features, make_model, target="diff", clip=None):
    """Returns (walk-forward y, walk-forward pred, holdout y, holdout pred) on the price_diff scale."""
    to_t, from_t = TARGETS[target]

    def fit_predict(train, test):
        yt = to_t(train)
        if clip:
            yt = yt.clip(*yt.quantile([clip, 1 - clip]))
        return np.asarray(from_t(make_model().fit(train[features], yt).predict(test[features]), test))

    wy, wp = [], []
    for m in WF_MONTHS:
        tr, te = df[df["month_year"] < m], df[df["month_year"] == m]
        wy.append(te["price_diff"].values)
        wp.append(fit_predict(tr, te))
    tr, te = df[df["month_year"] < HOLDOUT_START], df[df["month_year"] >= HOLDOUT_START]
    return np.concatenate(wy), np.concatenate(wp), te["price_diff"].values, fit_predict(tr, te)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def summarize(name, r):
    wy, wp, hy, hp = r
    return {"config": name, "wf_rmse": rmse(wy, wp), "wf_mae": mae(wy, wp),
            "ho_rmse": rmse(hy, hp), "ho_mae": mae(hy, hp)}


def main():
    raw = pd.read_csv(ROOT / "data" / "retail_price.csv")
    df = build_frame(raw)
    RATIO, BASE = FEATURE_SETS["ratio"], FEATURE_SETS["base (current)"]

    configs = {
        "current: rf / base / diff": (BASE, lambda: current_rf(), "diff", None),
        "persistence": (BASE, None, "diff", None),
    }
    # Hurdle grid
    for target, clip in [("logratio", None), ("logratio", 0.02), ("pct", 0.02)]:
        for cl in (3, 6):
            for rl in (2, 4, 8):
                for mf in (1.0, 0.5):
                    configs[f"hurdle c{cl} r{rl} mf{mf} / ratio / {target} clip{clip}"] = (
                        RATIO, lambda cl=cl, rl=rl, mf=mf: Hurdle(cl, rl, mf), target, clip)
    # Hurdle feature-set variants
    for fs in ["base", "base+ratio", "ratio+moves", "ratio+product", "ratio+calendar", "ratio+demand"]:
        feats = FEATURE_SETS["base (current)" if fs == "base" else fs]
        configs[f"hurdle c3 r4 / {fs} / logratio clip0.02"] = (
            feats, lambda: Hurdle(3, 4), "logratio", 0.02)
    # Extra trees on the log-ratio target (the leak-free stage-1 leader)
    from sklearn.ensemble import ExtraTreesRegressor
    for fs in ["base (current)", "ratio", "ratio+moves"]:
        for leaf in (4, 8):
            configs[f"extra trees leaf{leaf} / {fs} / logratio clip0.02"] = (
                FEATURE_SETS[fs], lambda leaf=leaf: ExtraTreesRegressor(
                    n_estimators=400, min_samples_leaf=leaf, max_features=0.7, random_state=42, n_jobs=-1),
                "logratio", 0.02)
    # GBR huber grid
    for n, lr, d in [(200, 0.03, 3), (400, 0.03, 3), (300, 0.05, 2), (600, 0.02, 2), (300, 0.03, 4)]:
        configs[f"gbr huber n{n} lr{lr} d{d} / ratio / diff"] = (RATIO, lambda n=n, lr=lr, d=d: gbr(n, lr, d),
                                                                  "diff", None)
    # Ensembles: average hurdle + gbr on the same target scale
    configs["avg(hurdle, gbr) / ratio / logratio"] = (
        RATIO, lambda: Average((Hurdle(3, 4), gbr())), "logratio", None)
    configs["avg(hurdle, gbr) / ratio / logratio clip.02"] = (
        RATIO, lambda: Average((Hurdle(3, 4), gbr())), "logratio", 0.02)

    results, preds = [], {}
    for name, (feats, make, target, clip) in configs.items():
        if make is None:
            wy = df[df["month_year"].isin(WF_MONTHS)]["price_diff"].values  # df is already in walk-forward order
            hy = df[df["month_year"] >= HOLDOUT_START]["price_diff"].values
            r = (wy, np.zeros_like(wy), hy, np.zeros_like(hy))
        else:
            r = predictions(df, feats, make, target, clip)
        preds[name] = r
        results.append(summarize(name, r))
        print(f"{results[-1]['wf_rmse']:.3f} {results[-1]['wf_mae']:.3f}  {name}", flush=True)

    res = pd.DataFrame(results).sort_values("wf_rmse").round(3)
    print("\n=== Stage 2 (sorted by walk-forward RMSE) ===")
    print(res.to_string(index=False))

    # ----- seed stability + bootstrap for the top 3 and the current model -----
    top = [c for c in res["config"] if c not in ("persistence",)][:3]
    base_name = "current: rf / base / diff"
    print("\n=== Seed stability (5 seeds, walk-forward) ===")
    for name in top:
        feats, make, target, clip = configs[name]
        scores = []
        for seed in range(5):
            def seeded(make=make, seed=seed):
                m = make()
                for attr in ("seed", "random_state"):
                    if hasattr(m, attr):
                        setattr(m, attr, seed)
                if hasattr(m, "steps"):  # imputer pipeline around a boosted model
                    m.steps[-1][1].set_params(random_state=seed)
                if hasattr(m, "models"):
                    m.models = tuple(clone(x).set_params(**({"seed": seed} if hasattr(x, "seed")
                                                            else {"random_state": seed})) for x in m.models)
                return m
            wy, wp, _, _ = predictions(df, feats, seeded, target, clip)
            scores.append((rmse(wy, wp), mae(wy, wp)))
        s = np.array(scores)
        print(f"{name}: rmse {s[:, 0].mean():.3f} ± {s[:, 0].std():.3f} "
              f"| mae {s[:, 1].mean():.3f} ± {s[:, 1].std():.3f}")

    rng = np.random.default_rng(0)
    for ref in (base_name, "persistence"):
        print(f"\n=== Paired bootstrap vs '{ref}' (walk-forward, 5000 resamples) ===")
        wy, wp_base = preds[ref][0], preds[ref][1]
        n = len(wy)
        idx = rng.integers(0, n, size=(5000, n))
        for name in top + [c for c in (base_name, "persistence") if c != ref]:
            wp = preds[name][1]
            d_sq = (wy - wp) ** 2 - (wy - wp_base) ** 2
            d_abs = np.abs(wy - wp) - np.abs(wy - wp_base)
            print(f"{name}: P(lower MSE) = {(d_sq[idx].mean(1) < 0).mean():.3f} | "
                  f"P(lower MAE) = {(d_abs[idx].mean(1) < 0).mean():.3f}")

    res.to_csv(ROOT / "reports" / "experiments_stage2.csv", index=False)


if __name__ == "__main__":
    main()
