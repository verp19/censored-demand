"""Match attendance from ESPN's public scoreboard API, seasons 2010/11 to 2024/25.

The data is not stored in this repository. Download it into data/ with

    python -m soldout.data

Every raw response is kept in data/raw, so an interrupted download continues where it stopped.
"""

import json
import ssl
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import certifi
import pandas as pd

API = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard?dates={day}"
DATA = Path(__file__).resolve().parent.parent / "data"
LEAGUES = {"eng.1": "Europe/London", "ger.1": "Europe/Berlin"}
SEASONS = range(2010, 2025)
WORKERS = 3  # each makes at most one request a second


def fetch(league, day):
    """The scoreboard of one league on one day (YYYYMMDD), from the cache if it is there."""
    path = DATA / "raw" / league / f"{day}.json"
    if not path.exists():
        started = time.monotonic()
        request = urllib.request.Request(API.format(league=league, day=day), headers={"User-Agent": "python"})
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            body = response.read()
        json.loads(body)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        time.sleep(max(0.0, 1.0 - (time.monotonic() - started)))
    return json.loads(path.read_text())


def match_days(league, season):
    """Days with matches: any response inside a season carries the calendar of the whole season."""
    calendar = fetch(league, f"{season}1001")["leagues"][0]["calendar"]
    return sorted({day[:10].replace("-", "") for day in calendar})


def parse(board, league, season):
    """One row per finished league match of a scoreboard response. Relegation play-offs are left out."""
    rows = []
    for event in board.get("events", []):
        game = event["competitions"][0]
        if not game["status"]["type"]["completed"] or "playoff" in event["season"]["slug"]:
            continue
        side = {team["homeAway"]: team for team in game["competitors"]}
        rows.append({
            "league": league, "season": season, "id": int(event["id"]), "kickoff": event["date"],
            "home": side["home"]["team"]["displayName"], "away": side["away"]["team"]["displayName"],
            "home_goals": int(side["home"]["score"]), "away_goals": int(side["away"]["score"]),
            "attendance": game.get("attendance") or 0, "venue": game.get("venue", {}).get("fullName", ""),
        })
    return rows


def download():
    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for league in LEAGUES:
            for season in SEASONS:
                days = match_days(league, season)
                for board in pool.map(partial(fetch, league), days):
                    rows += parse(board, league, season)
                print(f"{league} {season}/{(season + 1) % 100:02d}: {len(days)} match days", flush=True)
    matches = pd.DataFrame(rows).drop_duplicates("id").sort_values(["league", "kickoff", "id"])
    matches.to_csv(DATA / "matches.csv", index=False)
    print(f"data/matches.csv  {len(matches)} matches")


def load():
    """All finished matches, with the kickoff in the local time of the league."""
    if not (DATA / "matches.csv").exists():
        raise FileNotFoundError(f"{DATA} is empty, run: python -m soldout.data")
    matches = pd.read_csv(DATA / "matches.csv", keep_default_na=False)
    utc = pd.to_datetime(matches["kickoff"], utc=True)
    local = [utc[matches["league"] == league].dt.tz_convert(zone).dt.tz_localize(None)
             for league, zone in LEAGUES.items()]
    matches["kickoff"] = pd.concat(local)
    return matches.sort_values("kickoff").reset_index(drop=True)


if __name__ == "__main__":
    download()
