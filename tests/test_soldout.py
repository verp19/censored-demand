import numpy as np
import pandas as pd
import pytest

from soldout import checks, models, sample
from soldout.data import DATA, load, parse

needs_data = pytest.mark.skipif(not (DATA / "matches.csv").exists(), reason="run python -m soldout.data")
TRUE = np.array([1.0, 0.5, -0.3])


def censored_sample(rng, noise, n=20_000):
    """y* = X @ TRUE + 0.5 * noise, cut off at a limit that differs between observations."""
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    limit = np.where(rng.random(n) < 0.8, 1.2 + 0.3 * rng.standard_normal(n), np.inf)
    return X, np.minimum(X @ TRUE + 0.5 * noise(n), limit), limit


def test_tobit_recovers_parameters_that_ols_misses():
    X, y, limit = censored_sample(np.random.default_rng(0), np.random.default_rng(1).standard_normal)
    assert (y >= limit).mean() > 0.3
    b, g = models.tobit(X, y, limit)
    assert b == pytest.approx(TRUE, abs=0.02)
    assert np.exp(g) == pytest.approx([0.5], abs=0.01)
    below = y < limit
    for wrong, _ in (models.ols(X, y), models.ols(X[below], y[below])):
        assert abs(wrong[1] - 0.5) > 0.05


def test_tobit_is_ols_when_nothing_is_censored():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(3000), rng.standard_normal((3000, 2))])
    y = X @ TRUE + 0.5 * rng.standard_normal(3000)
    b, g = models.tobit(X, y, np.full(3000, np.inf))
    b_ols, s_ols = models.ols(X, y)
    assert b == pytest.approx(b_ols, abs=1e-5)
    # maximum likelihood divides the sum of squares by n, OLS by n - k
    assert np.exp(g) == pytest.approx([s_ols * np.sqrt(2997 / 3000)], abs=1e-5)


def test_tobit_recovers_a_scale_that_differs_between_groups():
    rng = np.random.default_rng(12)
    X, _, limit = censored_sample(rng, rng.standard_normal)
    Z = np.column_stack([np.ones(len(X)), X[:, 1] > 0])
    y = np.minimum(X @ TRUE + np.exp(Z @ [-1.2, 0.9]) * rng.standard_normal(len(X)), limit)
    b, g = models.tobit(X, y, limit, Z)
    assert b == pytest.approx(TRUE, abs=0.02)
    assert g == pytest.approx([-1.2, 0.9], abs=0.04)
    assert np.abs(models.tobit(X, y, limit)[0] - TRUE).max() > 0.04


def test_tobit_weights_act_like_repeated_rows():
    X, y, limit = censored_sample(np.random.default_rng(3), np.random.default_rng(4).standard_normal, n=2000)
    twice = np.arange(2000) < 700
    repeated = models.tobit(np.vstack([X, X[twice]]), np.append(y, y[twice]), np.append(limit, limit[twice]))
    weighted = models.tobit(X, y, limit, weights=1.0 + twice)
    assert np.concatenate(weighted) == pytest.approx(np.concatenate(repeated), abs=1e-5)
    assert np.concatenate(models.tobit(X, y, limit)) != pytest.approx(np.concatenate(repeated), abs=1e-3)


def test_clad_survives_heavy_tails_where_tobit_does_not():
    rng = np.random.default_rng(5)
    X, y, limit = censored_sample(rng, lambda n: rng.standard_t(2, n))
    assert models.clad(X, y, limit) == pytest.approx(TRUE, abs=0.03)
    assert np.abs(models.tobit(X, y, limit)[0] - TRUE).max() > 0.07


def test_lad_is_the_median_and_clad_reports_what_it_cannot_estimate():
    y = np.array([3.0, 1.0, 10.0, 2.0, 4.0])
    assert models.lad(np.ones((5, 1)), y) == pytest.approx([3.0])
    # the second group is always at its limit, so its level is unknown
    X = np.repeat(np.eye(2), 5, axis=0)
    b = models.clad(X, np.append(y, np.full(5, 7.0)), np.append(np.full(5, np.inf), np.full(5, 7.0)))
    assert b[0] == pytest.approx(3.0) and np.isnan(b[1])
    assert np.isnan(models.fitted(X, b)[5:]).all()


def test_expected_demand_above_a_floor():
    draws = np.exp(10 + 0.2 * np.random.default_rng(6).standard_normal(1_000_000))
    above = draws[draws >= np.exp(10.1)].mean()
    assert models.expected_demand(10, 0.2, 10.1) == pytest.approx(above, rel=2e-3)
    assert models.expected_demand(10, 0.2, -np.inf) == pytest.approx(np.exp(10 + 0.02))


def season(attendance, ground="club"):
    return pd.DataFrame({"ground": ground, "attendance": np.round(attendance).astype(int)})


def test_ceiling_rule_finds_a_planted_ceiling():
    rng = np.random.default_rng(7)
    demand = 30_000 * np.exp(0.15 * rng.standard_normal(19))
    # a full house is reported up to two hundred short of the 28,000 seats
    full = demand >= 28_000
    found = sample.ceilings(season(np.where(full, 28_000 - rng.integers(0, 200, 19), demand)))
    assert 4 <= full.sum() <= 15
    assert found.loc[full, "sold_out"].all()
    assert (demand[found["sold_out"] & ~full] > 0.98 * 28_000).all()
    limit = np.exp(found["limit"].to_numpy())
    assert limit[full] == pytest.approx(found["attendance"].to_numpy()[full])
    assert limit[~found["sold_out"]] == pytest.approx(found["attendance"].max())


def test_ceiling_rule_does_not_invent_a_ceiling():
    rng = np.random.default_rng(8)
    seasons = [season(20_000 * np.exp(0.08 * rng.standard_normal(19)), ground) for ground in range(500)]
    found = sample.ceilings(pd.concat(seasons, ignore_index=True))
    with_ceiling = found.groupby("ground")["sold_out"].transform("any")
    assert with_ceiling.mean() < 0.02
    assert np.isinf(found.loc[~with_ceiling, "limit"]).all()


def test_ceiling_rule_sees_a_raised_capacity_and_ignores_a_stray_maximum():
    raised = sample.ceilings(season([71_000] * 9 + [75_000] * 8))
    assert raised["sold_out"].all()
    stray = sample.ceilings(season([75_546, 61_000, 66_500, 70_100] + [73_700 - 30 * n for n in range(14)]))
    assert stray["sold_out"].tolist() == [True, False, False, False] + [True] * 14
    assert np.exp(stray["limit"][1]) == pytest.approx(75_546)


def test_positions_use_only_earlier_days():
    results = pd.DataFrame({"kickoff": pd.to_datetime(["2015-08-08", "2015-08-15", "2015-08-22"]),
                            "home": ["A", "C", "B"], "away": ["B", "A", "C"],
                            "home_goals": [2, 1, 0], "away_goals": [0, 1, 1]})
    ranks = sample.positions(results)
    # after the first day A leads, C is above B on goal difference; then A, C, B by points
    assert ranks["home_rank"].tolist() == [0.5, 0.5, 1.0]
    assert ranks["away_rank"].tolist() == [0.5, 0.0, 0.5]
    assert ranks.equals(sample.positions(results.assign(home_goals=[2, 1, 7])))


def test_prepare_drops_closed_doors_and_marks_derbies():
    kickoffs = ["2020-03-07 15", "2020-06-20 15", "2021-10-02 15", "2022-10-01 15", "2022-10-01 12"]
    matches = pd.DataFrame({
        "league": ["eng.1", "eng.1", "ger.1", "ger.1", "eng.1"], "season": [2019, 2019, 2021, 2022, 2022],
        "kickoff": pd.to_datetime(kickoffs), "home": ["Arsenal", "Arsenal", "Mainz", "Mainz", "Everton"],
        "away": ["Tottenham Hotspur", "Chelsea", "Schalke 04", "Schalke 04", "Fulham"],
        "home_goals": 1, "away_goals": 0, "attendance": [60_000, 300, 20_000, 30_000, 0],
    })
    kept = sample.prepare(matches)
    assert kept["kickoff"].dt.strftime("%Y-%m-%d").tolist() == ["2020-03-07", "2022-10-01"]
    assert kept["derby"].tolist() == [True, False]


def league(rng, clubs=12, seasons=3):
    """A double round robin in which the last club has a ground of 34,000 and demand around 34,700."""
    rows = []
    for year in range(2010, 2010 + seasons):
        day = pd.Timestamp(year, 8, 1, 15)
        for home in range(clubs):
            for away in range(clubs):
                if home != away:
                    day += pd.Timedelta(days=2)
                    crowd = 20_000 * np.exp(0.05 * home + 0.03 * (away - 5) + 0.08 * rng.standard_normal())
                    seats = 34_000 if home == clubs - 1 else np.inf
                    rows.append({"league": "eng.1", "season": year, "kickoff": day, "home": f"club {home}",
                                 "away": f"club {away}", "home_goals": rng.poisson(1.5),
                                 "away_goals": rng.poisson(1), "demand": crowd,
                                 "attendance": round(min(crowd, seats))})
    return pd.DataFrame(rows)


def test_pipeline_recovers_demand_of_a_club_that_sells_out():
    found = sample.ceilings(sample.prepare(league(np.random.default_rng(10))))
    kept = sample.identified(found)
    full = kept["home"] == "club 11"
    assert kept.loc[full, "sold_out"].mean() > 0.4 and kept.loc[~full, "sold_out"].mean() < 0.02
    medians, scales = checks.fit_models(kept)
    errors = medians[full].sub(np.log(kept.loc[full, "demand"]), axis=0).mean()
    assert errors[["Tobit, one scale", checks.BEST, "CLAD"]].abs().max() < 0.04
    assert errors[["OLS, ceiling ignored", "OLS, sold-out matches dropped"]].max() < -0.03
    crowd = checks.demand(kept, medians[checks.BEST], scales[checks.BEST])
    truth = 1 - kept.loc[full, "attendance"].sum() / kept.loc[full, "demand"].sum()
    assert checks.unmet(kept, crowd, kept["home"])["club 11"] == pytest.approx(truth, abs=0.02)


def test_artificial_cap_is_scored_against_what_it_hides():
    found = sample.ceilings(sample.prepare(league(np.random.default_rng(11))))
    free = sorted(found.loc[np.isinf(found["limit"]), "ground"].unique())
    fold = pd.Series(np.arange(len(free)) % 3, index=free)
    table, shares = checks.artificial(found, 0.5, fold)
    assert set(shares.index) == set(free)
    assert shares["truth"].between(0.01, 0.15).all()
    above = table["above the limit"]
    assert above[checks.BEST] == pytest.approx(above["hidden truth"], abs=0.02)
    assert above["OLS, ceiling ignored"] < above["hidden truth"] - 0.03
    assert table.loc["OLS, ceiling ignored", "mean error"] < -0.02 < table.loc[checks.BEST, "mean error"]


def test_parse_keeps_finished_league_matches():
    def event(number, completed, slug, attendance):
        teams = [{"homeAway": side, "score": "2", "team": {"displayName": side.title()}}
                 for side in ("away", "home")]
        game = {"status": {"type": {"completed": completed}}, "competitors": teams, "attendance": attendance}
        return {"id": str(number), "date": "2015-08-15T14:00Z", "season": {"slug": slug},
                "competitions": [game]}

    league_slug = "2015-16-league"
    board = {"events": [event(1, True, league_slug, 30_966), event(2, False, league_slug, 0),
                        event(3, True, league_slug + "-playoffs", 50_000), event(4, True, league_slug, None)]}
    rows = parse(board, "eng.1", 2015)
    assert [row["id"] for row in rows] == [1, 4]
    assert rows[0]["home"] == "Home" and rows[0]["attendance"] == 30_966 and rows[1]["attendance"] == 0


@needs_data
def test_downloaded_seasons_are_complete_and_known_grounds_behave():
    raw = load()
    sizes = raw.groupby(["league", "season"]).size()
    assert (sizes["eng.1"] == 380).all() and (sizes["ger.1"] == 306).all()
    matches = sample.ceilings(sample.prepare(raw))
    assert not ((matches["season"] == 2020) | (matches["kickoff"].between("2020-03-10", "2020-08-01"))).any()
    by_ground = matches.groupby("ground")["sold_out"].mean()
    assert by_ground["Arsenal 2010"] == 1 and by_ground["Bayern Munich 2012"] == 1
    assert by_ground["Wigan Athletic 2010"] == 0 and by_ground["Hertha Berlin 2013"] == 0
