"""Five estimates of latent demand and three checks of them against something known."""

import numpy as np
import pandas as pd

from soldout import models
from soldout.sample import ceilings, design, identified

BEST = "Tobit, scale by club"
MODELS = ["OLS, ceiling ignored", "OLS, sold-out matches dropped", "Tobit, one scale", BEST, "CLAD"]
MIN_SCALE = 20  # matches below the limit that a club needs for a scale of its own; the rest share one
# club, last season on the old ground, seasons on the new one (by the year they start)
MOVES = [("West Ham United", 2015, [2016]), ("Tottenham Hotspur", 2016, [2017, 2019])]


def arrays(sample):
    """Regressors of the mean, of the log scale (home club dummies), log attendance and its limit."""
    below = (sample["y"] < sample["limit"]).groupby(sample["home"]).transform("sum")
    clubs = pd.get_dummies(sample["home"].where(below >= MIN_SCALE, "other clubs")).to_numpy(dtype=float)
    return design(sample).to_numpy(), clubs, sample["y"].to_numpy(), sample["limit"].to_numpy()


def fit_models(sample):
    """By each model and for every match: the fitted median of log demand and the scale s, if there is one."""
    X, Z, y, limit = arrays(sample)
    below = y < limit
    b_one, g_one = models.tobit(X, y, limit)
    b_club, g_club = models.tobit(X, y, limit, Z)
    fits = [models.ols(X, y), models.ols(X[below], y[below]), (b_one, np.exp(g_one[0])),
            (b_club, np.exp(Z @ g_club)), (models.clad(X, y, limit), np.nan)]
    medians = {name: models.fitted(X, b) for name, (b, _) in zip(MODELS, fits, strict=True)}
    scales = {name: s for name, (_, s) in zip(MODELS, fits, strict=True)}
    return pd.DataFrame(medians, index=sample.index), pd.DataFrame(scales, index=sample.index)


def demand(sample, median, s):
    """Expected crowd without a ceiling: the attendance, or E[demand | demand >= attendance] if sold out."""
    y = sample["y"].to_numpy()
    return np.where(y >= sample["limit"], models.expected_demand(median, s, y), np.exp(y))


def unmet(sample, crowd, by):
    """Share of demand that did not fit in: 1 - attendance / demand, within groups."""
    crowd = pd.Series(crowd, index=sample.index).groupby(by).agg(lambda group: group.sum(skipna=False))
    return 1 - sample["attendance"].groupby(by).sum() / crowd


def score(sample, truth, rows=None):
    """Fit on a censored sample and compare with the log demand that was hidden from the models.

    Per model, over the chosen rows: mean and median error of the fitted log demand, the share of matches
    without an estimate, for sold-out matches the predicted demand above the limit as a share of the
    limit, and the correlation of estimated and true unmet demand over grounds with a sold-out match.
    Also returns the unmet demand of those grounds: the true one and the estimate of the best model.
    """
    medians, scales = fit_models(sample)
    part = sample if rows is None else sample[rows[sample.index]]
    medians, scales, truth = medians.loc[part.index], scales.loc[part.index], truth[part.index]
    full = part["y"] >= part["limit"]
    seats = part.loc[full, "attendance"].sum()
    shares = pd.DataFrame({name: unmet(part, demand(part, medians[name], scales[name]), part["ground"])
                           for name in MODELS}).assign(truth=unmet(part, np.exp(truth), part["ground"]))
    shares = shares[full.groupby(part["ground"]).any()]
    table = {"hidden truth": [0, 0, 0, np.exp(truth[full]).sum() / seats - 1, 1]}
    for name in MODELS:
        error = medians[name] - truth
        crowd = demand(part, medians[name], scales[name])
        table[name] = [error.mean(), error.median(), error.isna().mean(), crowd[full].sum() / seats - 1,
                       shares[name].corr(shares["truth"])]
    columns = ["mean error", "median error", "no estimate", "above the limit", "correlation by ground"]
    return pd.DataFrame(table, index=columns).T, shares[["truth", BEST]]


def simulated(sample, median, s, rng, heavy_tails=False):
    """Check 1. The real calendar and ceilings, demand drawn from a fitted Tobit model.

    With heavy tails the errors are Student with 3 degrees of freedom and the same variance.
    """
    noise = rng.standard_t(3, len(sample)) / np.sqrt(3) if heavy_tails else rng.standard_normal(len(sample))
    truth = median + s * noise
    limit = sample.groupby("ground")["limit"].transform("median")
    y = np.minimum(truth, limit)
    return identified(sample.assign(y=y, limit=limit, attendance=np.exp(y))), truth


def artificial(matches, quantile, fold):
    """Check 2. A ceiling imposed on grounds that never hit one, at a quantile of their attendance.

    `fold` gives a fold number to each such ground. The folds are capped in turn; the rest of the sample
    stays as it is, so that the capped grounds are a minority, as the grounds with a real ceiling are
    in the data. The models are scored on the capped fold against the attendance that the cap hides.
    """
    tables, shares = [], []
    for number in sorted(fold.unique()):
        chosen = matches["ground"].map(fold) == number
        cap = np.log(matches[chosen].groupby("ground")["attendance"].transform("quantile", quantile))
        limit = matches["limit"].where(~chosen, cap)
        y = np.minimum(matches["y"], limit)
        sample = identified(matches.assign(y=y, limit=limit, attendance=np.exp(y)))
        table, share = score(sample, matches["y"], chosen)
        tables.append(table)
        shares.append(share)
    return sum(tables) / len(tables), pd.concat(shares)


def stadium_moves(matches):
    """Check 3. Demand on the old ground by models that have not seen the new one, and what came next."""
    after = pd.Series(False, index=matches.index)
    for club, last, _ in MOVES:
        after |= (matches["home"] == club) & (matches["season"] > last)
    sample = identified(matches[~after])
    medians, scales = fit_models(sample)
    sample = sample.assign(tobit=demand(sample, medians[BEST], scales[BEST]),
                           tobit_median=np.exp(medians[BEST]), clad_median=np.exp(medians["CLAD"]))
    rows = []
    for club, last, new in MOVES:
        for season in [*range(last - 2, last + 1), *new]:
            played = matches[(matches["home"] == club) & (matches["season"] == season)]
            seen = sample[(sample["home"] == club) & (sample["season"] == season)]
            rows.append({"club": club, "season": season, "ground": played["venue"].mode()[0],
                         "matches": len(played), "sold out": played["sold_out"].sum(),
                         "attendance": played["attendance"].mean(), "highest": played["attendance"].max(),
                         "Tobit demand": seen["tobit"].mean(), "Tobit median": seen["tobit_median"].mean(),
                         "CLAD median": seen["clad_median"].mean()})
    return pd.DataFrame(rows)


def unmet_by_club(sample, weights=None):
    """Unmet demand over the club-seasons with a ceiling, by club and for all clubs together.

    By the Tobit model with a scale by club. The weights of matches are for the bootstrap.
    """
    X, Z, y, limit = arrays(sample)
    b, g = models.tobit(X, y, limit, Z, weights)
    capped = np.isfinite(limit)
    crowd, sample = demand(sample, X @ b, np.exp(Z @ g))[capped], sample[capped]
    everyone = pd.Series("all clubs", index=sample.index)
    return pd.concat([unmet(sample, crowd, everyone), unmet(sample, crowd, sample["home"])])


def by_club(sample, draws, rng):
    """Unmet demand with a 90% interval from a Bayesian bootstrap.

    Each draw refits the model with random exponential weights on matches. Unlike resampling, this
    never removes the few matches below the ceiling that identify a club-season.
    """
    weights = rng.exponential(size=(draws, len(sample)))
    shares = [unmet_by_club(sample, draw) for draw in [None, *weights]]
    low, high = pd.concat(shares[1:], axis=1).quantile([0.05, 0.95], axis=1).to_numpy()
    return pd.DataFrame({"unmet": shares[0], "low": low, "high": high})


def rule_sensitivity(open_matches, settings):
    """How the count of sold-out matches and the answer move with the two numbers of the ceiling rule."""
    rows = []
    for tolerance, repeats in settings:
        matches = ceilings(open_matches, tolerance, repeats)
        sample = identified(matches)
        rows.append({"tolerance": tolerance, "repeats": repeats, "sold out": matches["sold_out"].sum(),
                     "club-seasons with a ceiling": matches.loc[matches["sold_out"], "ground"].nunique(),
                     "of them with an estimate": sample.loc[sample["sold_out"], "ground"].nunique(),
                     "unmet demand": unmet_by_club(sample)["all clubs"]})
    return pd.DataFrame(rows)
