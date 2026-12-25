# Demand for football behind a sold-out sign

When a match sells out, the attendance figure is the number of seats, not the number of people who wanted
to come. How many would have come if the ground were bigger?

This project tries to answer from attendance alone, on the English Premier League and the German Bundesliga
of 2010/11-2024/25, and then checks the answer three ways, each closer to reality than the one before:

- **simulated demand**, where the truth is known by construction
- **an artificial cap**: real seasons that never sold out get a ceiling, and the models do not see the
  attendance above it
- **two stadium moves**: what the model said about demand at the old ground against the crowd at the new one

The short answer. For clubs that fill the ground for some matches and not for others, a censored regression
finds most of the hidden demand, and about 5% of demand does not get in. For the clubs that sell out almost
every match, which is where the question matters, attendance alone cannot answer it: the model either has
nothing to work with or gives a number that the stadium moves show to be far too low.

![Attendance under a ceiling, the artificial cap and the stadium moves](docs/results.png)

## Data

ESPN's public scoreboard API, no key: 10,290 league matches of 2010/11-2024/25 with the kickoff, the clubs,
the score and the attendance. 9,106 of them are used. Dropped: everything from 10 March 2020 to the end of
2020/21 (closed doors or a small permitted crowd), 2021/22 in Germany (capacity limits that changed during
the season) and matches without a reported attendance.

The data is not stored here, `python -m soldout.data` downloads it: one request per match day, at most
three a second, every response cached, so an interrupted download continues where it stopped.

## Which matches were sold out

Capacity is not in the data, and the names of grounds in it change with sponsors. So a ground is a club in a
season (Tottenham's move in April 2019 is split by hand), and its capacity is read off the attendance:

- a ceiling is the highest attendance that at least 5 matches of the season come within 1% of; up to two
  matches may stand above it (a miscounted crowd, a one-off bigger allocation)
- every match from the bottom of that pile-up upwards is sold out: its demand is known to be at least the
  attendance and nothing more
- the search is repeated on the matches that are left, because capacity can change during a season, for
  example when a new stand opens

| | matches | sold out | club-seasons | with a ceiling | of them without an estimate |
|---|---|---|---|---|---|
| England | 5,211 | 3,145 (60%) | 281 | 222 | 85 |
| Germany | 3,895 | 1,751 (45%) | 234 | 176 | 39 |

"Without an estimate" means fewer than three matches below the ceiling. Such a season says that demand was
above capacity and nothing about how far above.

The attendance is what the club announces. 41% of German figures are multiples of 100 against 1% of English
ones, and a club that announces the same round number for every big crowd looks like a club that sells out.

## Models

Log attendance on what is known before kickoff: the home club in that season (this holds capacity, the
price list and the number of season tickets fixed), the visiting club, a derby (25 pairs, listed by hand),
a weekday, an early or a late kickoff, the month, and the league position of both clubs on the morning of
the match.

1. **OLS, ceiling ignored**: the sold-out attendance is taken for demand.
2. **OLS, sold-out matches dropped.**
3. **Tobit, one scale**: an upper limit that differs between matches, maximum likelihood written with SciPy.
4. **Tobit, scale by club.** The spread of attendance differs a lot between clubs: estimated by club, the
   scale of the errors runs from 0.022 to 0.182 against 0.077 for all clubs together. 49 clubs of 68 have 20
   or more matches that were not sold out and get a scale of their own, the rest share one.
5. **CLAD**, Powell's censored least absolute deviations by the iterative algorithm of Buchinsky: a median
   regression (a linear programme) on the matches whose fitted median is below their limit, repeated until
   that set stops changing. It does not need normal errors, but it gives a median and no distribution.

Demand at a sold-out match is the expected crowd given that it was at least the attendance. The regression
sample is 6,894 matches of 391 club-seasons, 40% of them sold out.

## Checks 1 and 2: a known answer

Check 1 keeps the real fixtures and ceilings and draws demand from model 4, with normal errors or with
Student errors with 3 degrees of freedom. Check 2 takes the 50 club-seasons (890 matches) without a pile-up
even of three matches and puts a ceiling on them that hides the top 30% or the top 70% of their matches.
A quarter of them are capped at a time and the rest of the data stays as it is: when all were capped at
once, every visit of the biggest clubs was hidden and their pull could not be estimated.

Demand above the limit at sold-out matches, % of the seats:

| | simulated, normal | simulated, heavy tails | cap on the top 30% | cap on the top 70% |
|---|---|---|---|---|
| truth | 8.7 | 8.1 | 9.0 | 15.0 |
| OLS, ceiling ignored | 5.1 | 5.3 | 3.7 | 5.0 |
| OLS, sold-out matches dropped | 6.3 | 6.9 | 4.5 | 6.0 |
| Tobit, one scale | 10.3 | 10.8 | 6.6 | 11.1 |
| Tobit, scale by club | 8.3 | 8.6 | 7.6 | 12.5 |

- **Both OLS versions miss most of it** on real attendance: half at best.
- **One scale for all clubs gets the clubs wrong.** Under the lighter cap its estimate of unmet demand by
  club-season correlates with the truth at -0.31. With a scale by club the correlation is 0.77 and 0.83
  under the two caps (the middle panel of the figure shows the second).
- **The Tobit with a scale by club is close but low on real attendance**: it finds 7.6 points of 9.0 and
  12.5 of 15.0, which suggests that real crowds have a longer upper tail than a normal one.
- **CLAD agrees on the median where it has an answer**: its median error of log demand is 0.000 in three
  columns and -0.024 in the last, against -0.018 to -0.067 for the first OLS. But it has no estimate for
  3-5% of matches in the simulation and for 10% under the heavier cap, because a club-season whose median
  is above the ceiling drops out.

## Check 3: two stadium moves

The models are fitted without the seasons after the move. Mean attendance and the demand by model 4:

| club | season | ground | sold out | attendance | model demand |
|---|---|---|---|---|---|
| West Ham | 2013/14 | Boleyn Ground | 12 of 19 | 34,197 | 35,447 |
| | 2014/15 | Boleyn Ground | 17 of 19 | 34,871 | no estimate |
| | 2015/16 | Boleyn Ground | 18 of 19 | 34,910 | no estimate |
| | 2016/17 | London Stadium | 19 of 19 | 56,972 | |
| Tottenham | 2014/15 | White Hart Lane | 18 of 19 | 35,728 | no estimate |
| | 2015/16 | White Hart Lane | 15 of 19 | 35,776 | 38,183 |
| | 2016/17 | White Hart Lane | 16 of 19 | 31,639 | 33,831 |
| | 2017/18 | Wembley Stadium | 0 of 19 | 68,052 | |
| | 2019/20, to March | Tottenham Hotspur Stadium | 0 of 14 | 59,384 | |

Where the model answers, it puts demand one to two and a half thousand above the attendance. The new
grounds then drew over 20,000 more, and West Ham filled theirs at once. A new ground changes demand too:
prices, novelty and the number of season tickets all move, so this is a sanity check and not a measurement.
But the gap is far too wide to blame on that alone. The model sees only how attendance moves from match to
match within a season. It cannot see the people who never try to get a ticket at a ground that is always
full, and it takes the few matches just under the ceiling for free demand, which they probably are not.

## What the model says

Unmet demand as a share of demand, over the club-seasons with a ceiling and an estimate: **5.2%** (90%
interval 4.9-5.4%). For the clubs that sell out most often, with five seasons or more:

| club | seasons | matches sold out | seasons with an estimate | unmet demand | 90% interval |
|---|---|---|---|---|---|
| Bayern Munich | 13 | 100.0% | 0 | | |
| Arsenal | 14 | 97.3% | 1 | 7.2% | 5.4-8.7% |
| Manchester United | 14 | 96.9% | 0 | | |
| Borussia Dortmund | 13 | 89.4% | 4 | 7.4% | 6.1-9.0% |
| Chelsea | 14 | 87.0% | 5 | 13.1% | 9.8-17.2% |
| West Ham United | 13 | 85.4% | 2 | 4.9% | 3.8-6.3% |
| Norwich City | 6 | 84.4% | 3 | 7.1% | 5.9-8.1% |
| Liverpool | 14 | 83.8% | 6 | 7.6% | 6.0-10.0% |
| Manchester City | 14 | 79.8% | 10 | 4.5% | 3.9-5.1% |
| Brighton & Hove Albion | 7 | 78.1% | 6 | 4.7% | 3.1-6.8% |
| Schalke 04 | 11 | 76.5% | 6 | 5.8% | 5.1-6.4% |
| Leicester City | 9 | 73.1% | 7 | 3.6% | 2.9-4.4% |
| SC Freiburg | 12 | 67.3% | 8 | 4.9% | 4.3-5.4% |
| AFC Bournemouth | 8 | 65.1% | 5 | 3.3% | 2.7-3.9% |
| Everton | 14 | 62.3% | 5 | 4.3% | 3.7-5.0% |

The intervals are a Bayesian bootstrap over matches: the model is refitted 100 times with random weights.
They describe the noise for a given rule and a given model, and both of those matter more:

| within | matches near | sold out | club-seasons with a ceiling | of them with an estimate | unmet demand |
|---|---|---|---|---|---|
| 0.5% | 5 | 4,052 | 360 | 280 | 4.4% |
| **1%** | **5** | **4,896** | **398** | **274** | **5.2%** |
| 2% | 5 | 5,817 | 437 | 247 | 6.4% |
| 1% | 4 | 5,388 | 432 | 276 | 5.6% |
| 1% | 7 | 4,236 | 332 | 228 | 4.6% |

## What does not hold

- **The clubs the question is about have no answer.** Bayern sold out every match of 13 seasons, Manchester
  United and Arsenal have one season with an estimate between them. Their numbers in the table, where there
  are any, come from the rare seasons with a few matches just under the ceiling.
- **Check 3 says the numbers are a floor, and a low one.** Read 5% as the demand that spills over on the day
  at clubs that are sometimes full, not as the size of the stand to build.
- **The model is low even where it works**: it finds about five sixths of the hidden demand in check 2.
- **The ceiling rule is a guess at capacity.** The answer moves from 4.4% to 6.4% with its two numbers. A
  ground that fills fewer than five times a season counts as never full, a stand closed for one match looks
  like weak demand, and tickets sold are not people in seats.
- **Prices are not in the data.** Demand here is demand at the prices the clubs charged, and a club that
  sells out every match may be charging less than it could.
- Matches of a club in a season are treated as independent given the regressors, and the pull of a visiting
  club is one number for 15 seasons.
- The rule and the scale by club were changed after looking at the data: the first rule took the season
  maximum for capacity and broke on a stray maximum and on a stand opened in mid-season, the first Tobit had
  one scale. The checks were rerun after each change, but they are not a clean holdout.

## Structure

```
soldout/data.py      download and cache the scoreboards, one row per match
soldout/sample.py    league positions, the rule for sold-out matches, the regressors
soldout/models.py    OLS, Tobit with its Hessian, median regression as a linear programme, CLAD
soldout/checks.py    the five models side by side, the three checks, the bootstrap
soldout/report.py    the tables and the figure of this page
```

Tests check that the Tobit recovers known parameters and a scale that differs between groups, equals OLS when
nothing is censored and treats weights as repeated rows; that CLAD holds under heavy tails where the Tobit
does not; that the rule finds a planted ceiling, a raised capacity and a stray maximum and does not invent a
ceiling in free attendance; and that the whole pipeline recovers the demand of a club that sells out.

```
pip install -r requirements.txt -r requirements-dev.txt
python -m soldout.data      # about twenty minutes
python -m soldout.report    # a minute or two
pytest
```

## References

- Tobin J. (1958). Estimation of relationships for limited dependent variables. Econometrica 26.
- Powell J. (1984). Least absolute deviations estimation for the censored regression model. Journal of
  Econometrics 25.
- Buchinsky M. (1994). Changes in the U.S. wage structure 1963-1987: application of quantile regression.
  Econometrica 62.
- Rubin D. (1981). The Bayesian bootstrap. The Annals of Statistics 9.
