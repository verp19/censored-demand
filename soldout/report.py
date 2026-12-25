"""The numbers and the figure of the README.

    python -m soldout.report
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soldout import checks, data, sample

DOCS = Path(__file__).resolve().parent.parent / "docs"
DRAWS = 100  # bootstrap draws for the intervals
REPEATS = 5  # simulated copies of the data in check 1
FOLDS = 4  # check 2 caps a quarter of the grounds without a ceiling at a time
SETTINGS = [(0.005, 5), (0.01, 5), (0.02, 5), (0.01, 4), (0.01, 7)]  # tolerance and repeats of the rule


def describe(raw, matches):
    print(f"{len(raw)} league matches, seasons {raw['season'].min()}/{raw['season'].min() % 100 + 1} to "
          f"{raw['season'].max()}/{raw['season'].max() % 100 + 1}; {len(matches)} of them with a crowd that "
          f"health rules did not limit\n")
    matches = pd.concat([matches, matches.assign(league="both")])
    grounds = matches.groupby(["league", "ground"]).agg(sold=("sold_out", "sum"), n=("y", "size"))
    table = matches.groupby("league").agg(matches=("y", "size"), sold_out=("sold_out", "sum"),
                                          share=("sold_out", "mean"))
    table["club-seasons"] = grounds.groupby("league").size()
    table["with a ceiling"] = (grounds["sold"] > 0).groupby("league").sum()
    table["no estimate possible"] = (grounds["n"] - grounds["sold"] < sample.MIN_OPEN).groupby("league").sum()
    table["round attendance"] = (matches["attendance"] % 100 == 0).groupby(matches["league"]).mean()
    print(table.to_string(), "\n")


def simulation(real, median, s, rng):
    """Check 1, averaged over simulated copies of the real seasons."""
    for heavy in (False, True):
        tables = [checks.score(*checks.simulated(real, median, s, rng, heavy))[0] for _ in range(REPEATS)]
        print("Check 1, simulated demand with", "Student(3) errors" if heavy else "normal errors")
        print((sum(tables) / REPEATS).to_string(), "\n")


def artificial(open_matches, matches, rng):
    """Check 2 at a light and a heavy cap. Returns the true and estimated unmet demand at the heavy one.

    The cap is put on club-seasons of ten matches or more without a pile-up even of three matches.
    """
    loose = sample.ceilings(open_matches, repeats=3)
    sizes = loose.loc[np.isinf(loose["limit"]), "ground"].value_counts()
    free = sorted(sizes.index[sizes >= 10])
    fold = pd.Series(rng.integers(FOLDS, size=len(free)), index=free)
    for quantile in (0.7, 0.3):
        table, shares = checks.artificial(matches, quantile, fold)
        print(f"Check 2, a cap at the {quantile:.0%} quantile of attendance on {len(free)} club-seasons "
              f"without a ceiling, {sizes[free].sum()} matches")
        print(table.to_string(), "\n")
    return shares


def clubs(matches, real, rng):
    """The clubs that sell out most often: what the best model says about their unmet demand."""
    table = matches.groupby("home").agg(seasons=("season", "nunique"), sold_out=("sold_out", "mean"))
    for name, part in (("seasons with a ceiling", matches), ("of them with an estimate", real)):
        table[name] = part[np.isfinite(part["limit"])].groupby("home")["season"].nunique()
    shares = checks.by_club(real, DRAWS, rng)
    table = table.fillna(0).join(shares)
    table = table[table["seasons"] >= 5].sort_values("sold_out", ascending=False).head(15)
    print("Unmet demand in the club-seasons with a ceiling and an estimate, share of demand, 90% interval")
    print("all clubs:", shares.loc["all clubs"].round(3).to_dict())
    print("the clubs that sell out most often, five seasons or more:")
    print(table.to_string(), "\n")


def figure(matches, points, moves):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    top = matches.groupby("ground")["attendance"].transform("max")
    ax.hist(matches["attendance"] / top, bins=np.arange(0.6, 1.0001, 0.01), color="tab:blue")
    ax.set_xlabel("attendance / highest attendance of the club that season")
    ax.set_ylabel("matches")
    ax.set_title("Attendance piles up under a ceiling")

    ax = axes[1]
    ax.scatter(points["truth"], points[checks.BEST], s=8, color="tab:blue", alpha=0.5)
    ax.axline((0, 0), slope=1, color="black", lw=1)
    ax.set_xlabel("share of demand hidden by the cap, by club-season")
    ax.set_ylabel("Tobit estimate from the capped data")
    ax.set_title("Check 2: a cap imposed on real attendance")

    ax = axes[2]
    old = moves["season"] <= moves["club"].map({club: last for club, last, _ in checks.MOVES})
    for part, name, color in ((old, "old ground", "tab:blue"), (~old, "new ground", "tab:orange")):
        ax.bar(moves.index[part], moves.loc[part, "attendance"], color=color, label=name)
    ax.scatter(moves.index, moves["Tobit demand"], color="black", marker="_", s=300, label="Tobit demand")
    ax.set_xticks(moves.index, moves["club"].str[:4] + ".\n" + moves["season"].astype(str).str[2:])
    ax.set_xlabel("club and the year the season starts")
    ax.set_ylabel("mean attendance")
    ax.set_title("Check 3: a move to a bigger ground")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "results.png", dpi=150)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.3f}".format)
    rng = np.random.default_rng(0)
    raw = data.load()
    open_matches = sample.prepare(raw)
    matches = sample.ceilings(open_matches)
    describe(raw, matches)

    real = sample.identified(matches)
    medians, scales = checks.fit_models(real)
    by_club = scales[checks.BEST].groupby(real["home"]).first()
    print(f"Regression sample: {len(real)} matches of {real['ground'].nunique()} club-seasons, "
          f"{real['sold_out'].mean():.1%} sold out")
    print(f"Scale of the Tobit errors: {scales['Tobit, one scale'].iloc[0]:.3f} if it is common, from "
          f"{by_club.min():.3f} ({by_club.idxmin()}) to {by_club.max():.3f} ({by_club.idxmax()}) by club; "
          f"{checks.arrays(real)[1].shape[1] - 1} clubs of {len(by_club)} have a scale of their own\n")

    simulation(real, medians[checks.BEST], scales[checks.BEST], rng)
    points = artificial(open_matches, matches, rng)
    moves = checks.stadium_moves(matches)
    print("Check 3, stadium moves")
    print(moves.to_string(float_format="{:.0f}".format), "\n")
    clubs(matches, real, rng)
    print("Sensitivity to the ceiling rule")
    print(checks.rule_sensitivity(open_matches, SETTINGS).to_string(), "\n")
    figure(matches, points, moves)


if __name__ == "__main__":
    main()
