"""From raw matches to a regression sample: league positions, attendance ceilings, the design matrix."""

import numpy as np
import pandas as pd

TOLERANCE, REPEATS, OUTLIERS = 0.01, 5, 2  # the rule for a sold-out match, see pile_ups
MIN_OPEN = 3  # a club-season needs this many matches below the ceiling to say anything about demand
# ESPN renames grounds with their sponsors, so a ground is a club and a season; one move was mid-season
MOVED = {("Tottenham Hotspur", 2018): "2019-04-01"}
DERBIES = {frozenset(pair.split(" - ")) for pair in [
    "Arsenal - Tottenham Hotspur", "Arsenal - Chelsea", "Chelsea - Tottenham Hotspur", "Chelsea - Fulham",
    "West Ham United - Tottenham Hotspur", "Crystal Palace - Brighton & Hove Albion", "Liverpool - Everton",
    "Manchester United - Manchester City", "Manchester United - Liverpool", "Newcastle United - Sunderland",
    "Aston Villa - Birmingham City", "Aston Villa - West Bromwich Albion", "Swansea City - Cardiff City",
    "West Bromwich Albion - Wolverhampton Wanderers", "Borussia Dortmund - Schalke 04",
    "Borussia Dortmund - Bayern Munich", "Hamburg SV - Werder Bremen", "Hamburg SV - St. Pauli",
    "FC Cologne - Borussia Mönchengladbach", "FC Cologne - Bayer Leverkusen", "Eintracht Frankfurt - Mainz",
    "Bayern Munich - 1. FC Nürnberg", "Hertha Berlin - 1. FC Union Berlin", "VfB Stuttgart - SC Freiburg",
    "Hannover 96 - TSV Eintracht Braunschweig",
]}


def positions(season):
    """League position of both clubs on the morning of the match, scaled from 0 (top) to 1 (bottom).

    Points, then goal difference, from the results of earlier days. Before the first round everyone is 0.5.
    """
    sides, day = [], season["kickoff"].dt.normalize()
    for side, sign in (("home", 1), ("away", -1)):
        margin = sign * (season["home_goals"] - season["away_goals"])
        score = 3 * (margin > 0) + (margin == 0) + margin / 1000
        sides.append(pd.DataFrame({"day": day, "club": season[side], "score": score}))
    table = pd.concat(sides).pivot_table(index="day", columns="club", values="score", aggfunc="sum")
    before = table.fillna(0).cumsum().shift(fill_value=0)
    rank = (before.rank(axis=1, ascending=False) - 1) / (before.shape[1] - 1)
    days = rank.index.get_indexer(day)
    return pd.DataFrame({side + "_rank": rank.to_numpy()[days, rank.columns.get_indexer(season[side])]
                         for side in ("home", "away")}, index=season.index)


def prepare(matches):
    """Matches played in front of a crowd that was not limited by health rules, with regressors.

    Dropped: everything from 10 March 2020 to the end of 2020/21 (closed doors), 2021/22 outside England
    (capacity limits that changed during the season) and matches without a reported attendance.
    """
    ranks = pd.concat([positions(season) for _, season in matches.groupby(["league", "season"])])
    matches = matches.join(ranks)
    closed = (matches["kickoff"] >= "2020-03-10") & (matches["season"] <= 2020)
    limited = (matches["season"] == 2021) & (matches["league"] != "eng.1")
    matches = matches[~closed & ~limited & (matches["attendance"] > 0)].copy()
    matches["ground"] = matches["home"] + " " + matches["season"].astype(str)
    for (club, season), day in MOVED.items():
        after = (matches["home"] == club) & (matches["season"] == season) & (matches["kickoff"] >= day)
        matches.loc[after, "ground"] += " new ground"
    pairs = [frozenset(pair) for pair in zip(matches["home"], matches["away"], strict=True)]
    matches["derby"] = [pair in DERBIES for pair in pairs]
    matches["y"] = np.log(matches["attendance"])
    return matches.reset_index(drop=True)


def pile_ups(attendance, tolerance, repeats):
    """Sold-out matches of one ground: those in a pile-up of attendance under a ceiling.

    A ceiling is the highest attendance that at least `repeats` matches come within `tolerance` of, itself
    included. Up to OUTLIERS matches may stand above it: a miscounted crowd, a one-off bigger allocation.
    Everything from the bottom of the pile-up upwards is sold out. The search is then repeated on the
    matches that are left, because capacity can change during a season, until no pile-up is found.
    """
    sold = np.zeros(len(attendance), dtype=bool)
    while True:
        left = np.sort(attendance[~sold])[::-1]
        floors = [(1 - tolerance) * level for level in left[:OUTLIERS + 1]
                  if np.sum(left[left <= level] >= (1 - tolerance) * level) >= repeats]
        if not floors:
            return sold
        sold |= attendance >= floors[0]


def ceilings(matches, tolerance=TOLERANCE, repeats=REPEATS):
    """Find the sold-out matches. Capacity is not in the data, see pile_ups for the rule.

    Adds two columns: sold_out, and limit, the log of the censoring point: the attendance itself for
    a sold-out match, the highest sold-out attendance of the ground for its other matches, infinity for
    a ground that never sold out.
    """
    by_ground = matches.groupby("ground")["attendance"]
    sold_out = by_ground.transform(lambda crowd: pile_ups(crowd.to_numpy(), tolerance, repeats)).astype(bool)
    top = matches["attendance"].where(sold_out).groupby(matches["ground"]).transform("max").fillna(np.inf)
    return matches.assign(sold_out=sold_out, limit=np.log(np.where(sold_out, matches["attendance"], top)))


def identified(sample):
    """Grounds with enough matches below the limit. The rest give a lower bound on demand and no more."""
    below = (sample["y"] < sample["limit"]).groupby(sample["ground"]).transform("sum")
    return sample[below >= MIN_OPEN]


def design(sample):
    """Regressors known before kickoff, as a matrix.

    Home club by season, visiting club (one left out per league), derby, month, weekday and kickoff time,
    league position of both clubs.
    """
    kickoff = sample["kickoff"].dt
    visitors = pd.get_dummies(sample["away"]).drop(columns=sample.groupby("league")["away"].min())
    clock = pd.DataFrame({"weekday": kickoff.day_of_week < 5, "early": kickoff.hour < 14,
                          "late": kickoff.hour >= 19}, index=sample.index)
    parts = [pd.get_dummies(sample["ground"]), visitors.add_prefix("visitor "), clock,
             pd.get_dummies(kickoff.month, prefix="month", drop_first=True),
             sample[["derby", "home_rank", "away_rank"]]]
    return pd.concat(parts, axis=1).astype(float)
