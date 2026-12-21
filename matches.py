"""Stage 1 of the Dixon-Coles pipeline (see steps.md): collect past match results.

Downloads results from football-data.co.uk for the current Premier League season
and the previous seasons, then keeps every match that involves at least one team
in this season's Premier League. Promoted teams' previous seasons come from the
Championship, so that league is fetched too unless --pl-only is given.

football-data.co.uk posts results a few days after they happen, so this season's
latest Premier League results are filled in from fixturedownload.com (without xG).

Output is one row per match: date, home, away, score (plus league, season and
xG where the source provides it).

Usage:
    .venv/bin/python matches.py                    # current + 2 previous seasons -> matches.csv
    .venv/bin/python matches.py --seasons 4 --out data/matches.csv
    .venv/bin/python matches.py --pl-only
"""

from __future__ import annotations

import os
import argparse
import csv
import io
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime

BASE_URL = "https://football-data.co.uk/mmz4281/{season}/{division}.csv"
# football-data.co.uk publishes results a few days late; fixturedownload.com is quicker.
LATEST_URL = "https://fixturedownload.com/download/epl-{start_year}-GMTStandardTime.csv"
LATEST_NAME_MAP = {"Man Utd": "Man United", "Spurs": "Tottenham"}
PREMIER_LEAGUE = "E0"
CHAMPIONSHIP = "E1"
LEAGUE_NAMES = {PREMIER_LEAGUE: "Premier League", CHAMPIONSHIP: "Championship"}


@dataclass
class Match:
    date: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    league: str
    season: str
    home_xg: float | None = None
    away_xg: float | None = None

    @property
    def score(self) -> str:
        return f"{self.home_goals}-{self.away_goals}"


def current_season_start(today: date | None = None) -> int:
    """Year the current season started; seasons start in August."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code(start_year: int) -> str:
    """2026 -> '2627', the code football-data.co.uk uses for 2026-27."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def fetch_csv(season: str, division: str) -> list[dict[str, str]]:
    url = BASE_URL.format(season=season, division=division)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (matches.py)"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    text = raw.decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def parse_date(value: str) -> date:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date: {value!r}")


def parse_float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def parse_rows(rows: list[dict[str, str]], division: str, start_year: int) -> list[Match]:
    matches = []
    for row in rows:
        home, away = (row.get("HomeTeam") or "").strip(), (row.get("AwayTeam") or "").strip()
        hg, ag = (row.get("FTHG") or "").strip(), (row.get("FTAG") or "").strip()
        if not (home and away and hg and ag and row.get("Date")):
            continue  # blank trailing lines or matches not yet played
        matches.append(
            Match(
                date=parse_date(row["Date"]),
                home=home,
                away=away,
                home_goals=int(float(hg)),
                away_goals=int(float(ag)),
                league=LEAGUE_NAMES[division],
                season=season_label(start_year),
                home_xg=parse_float(row.get("HxG")),
                away_xg=parse_float(row.get("AxG")),
            )
        )
    return matches


def latest_results(start_year: int, known: list[Match]) -> list[Match]:
    """This season's Premier League results from fixturedownload.com that `known` lacks.

    These rows have no xG.
    """
    url = LATEST_URL.format(start_year=start_year)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (matches.py)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))

    teams = {m.home for m in known} | {m.away for m in known}
    have = {(m.home, m.away) for m in known}  # each pairing happens once a season
    extra = []
    for row in rows:
        result = (row.get("Result") or "").replace(" ", "")
        if "-" not in result:
            continue  # not played yet
        home = LATEST_NAME_MAP.get(row["Home Team"], row["Home Team"])
        away = LATEST_NAME_MAP.get(row["Away Team"], row["Away Team"])
        unknown = {home, away} - teams
        if unknown:
            raise SystemExit(f"fixturedownload.com team name(s) {unknown} not recognised: add them to LATEST_NAME_MAP")
        if (home, away) in have:
            continue
        hg, ag = result.split("-")
        extra.append(
            Match(
                date=datetime.strptime(row["Date"], "%d/%m/%Y %H:%M").date(),
                home=home,
                away=away,
                home_goals=int(hg),
                away_goals=int(ag),
                league=LEAGUE_NAMES[PREMIER_LEAGUE],
                season=season_label(start_year),
            )
        )
    return extra


def load_matches(seasons: int, include_championship: bool) -> tuple[list[Match], set[str]]:
    current = current_season_start()
    divisions = [PREMIER_LEAGUE] + ([CHAMPIONSHIP] if include_championship else [])

    current_pl = parse_rows(fetch_csv(season_code(current), PREMIER_LEAGUE), PREMIER_LEAGUE, current)
    if not current_pl:
        raise SystemExit(f"No Premier League results found yet for {season_label(current)}.")
    teams = {m.home for m in current_pl} | {m.away for m in current_pl}

    print(f"Fetching latest {season_label(current)} results from fixturedownload.com...", file=sys.stderr)
    extra = latest_results(current, current_pl)
    for m in extra:
        print(f"  added {m.date} {m.home} {m.score} {m.away}", file=sys.stderr)
    current_pl += extra

    all_matches = list(current_pl)
    for start_year in range(current - seasons + 1, current + 1):
        for division in divisions:
            if start_year == current and division == PREMIER_LEAGUE:
                continue  # already fetched
            print(f"Fetching {LEAGUE_NAMES[division]} {season_label(start_year)}...", file=sys.stderr)
            all_matches += parse_rows(fetch_csv(season_code(start_year), division), division, start_year)

    relevant = [m for m in all_matches if m.home in teams or m.away in teams]
    relevant.sort(key=lambda m: (m.date, m.home))
    return relevant, teams


def write_csv(matches: list[Match], path: str) -> None:
    columns = [f.name for f in fields(Match)]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for m in matches:
            row = asdict(m)
            row["date"] = m.date.isoformat()
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, default=3, help="number of seasons including the current one (default 3)")
    parser.add_argument("--pl-only", action="store_true", help="skip Championship matches of promoted teams")
    parser.add_argument("--out", default="matches.csv", help="output CSV path (default matches.csv)")
    args = parser.parse_args()

    dirname = os.path.dirname(args.out)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    matches, teams = load_matches(args.seasons, include_championship=not args.pl_only)
    write_csv(matches, args.out)

    print(f"\n{len(teams)} current Premier League teams: {', '.join(sorted(teams))}")
    print(f"{len(matches)} matches written to {args.out}\n")
    print(f"{'Date':<12}{'Home':<18}{'Away':<18}Score")
    for m in matches[-5:]:
        print(f"{m.date.strftime('%b %d'):<12}{m.home:<18}{m.away:<18}{m.score}")


if __name__ == "__main__":
    main()
