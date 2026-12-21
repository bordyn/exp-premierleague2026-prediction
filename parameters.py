"""Stages 2 and 3 of the Dixon-Coles pipeline (see steps.md): weight, fit, and the fitted parameters.

Stage 2, weight and fit: reads the matches from Stage 1 (matches.py), gives each one a
time-decay weight of e^(-xi * days ago), then finds the parameters that maximise the
weighted Dixon-Coles log-likelihood:

    home goals ~ Poisson(lambda),  lambda = attack[home] * defence[away] * home_advantage
    away goals ~ Poisson(mu),      mu     = attack[away] * defence[home]

with the tau correction for 0-0, 1-0, 0-1 and 1-1 controlled by rho. Every team in the
input is fitted, including relegated and Championship sides, because they are the
opponents that the current teams' ratings are measured against.

Stage 3, fitted parameters: keeps the 20 current Premier League teams and rescales them
so their attacks have a geometric mean of 1. Each defence is multiplied by the same
factor, which leaves every expected-goals value unchanged. The result is 40 team
ratings, one home advantage and one rho.

A higher defence number means a team concedes more.

Usage:
    .venv/bin/python parameters.py                 # .data/matches.csv -> .data/ratings.json, .csv, .png
    .venv/bin/python parameters.py --half-life 180 --as-of 2026-12-19 --no-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import date

import numpy as np
from scipy.optimize import minimize

EXPECTED_TEAMS = 20
HOME_ADVANTAGE_RANGE = (1.0, 1.5)
RHO_RANGE = (-0.25, 0.05)


# --- Stage 2: weight and fit -------------------------------------------------------------


def load_matches(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["date"] = date.fromisoformat(r["date"])
        r["home_goals"] = int(r["home_goals"])
        r["away_goals"] = int(r["away_goals"])
    return rows


def time_weights(dates: list[date], as_of: date, half_life_days: float) -> tuple[np.ndarray, float]:
    """Weight e^(-xi * days ago), with xi chosen so a match half_life_days old counts 0.5."""
    xi = math.log(2) / half_life_days
    days_ago = np.array([(as_of - d).days for d in dates], dtype=float)
    return np.exp(-xi * np.clip(days_ago, 0, None)), xi


class DixonColes:
    """Weighted Dixon-Coles likelihood with an analytic gradient.

    Parameter vector: [log attack (n), log defence (n), log home advantage, rho].
    Log attacks are centred inside the model, so the optimiser can move them freely.
    """

    def __init__(self, home_idx, away_idx, home_goals, away_goals, weights, n_teams):
        self.h, self.a = home_idx, away_idx
        self.x, self.y = home_goals.astype(float), away_goals.astype(float)
        self.w, self.n = weights, n_teams
        self.is00 = (home_goals == 0) & (away_goals == 0)
        self.is10 = (home_goals == 1) & (away_goals == 0)
        self.is01 = (home_goals == 0) & (away_goals == 1)
        self.is11 = (home_goals == 1) & (away_goals == 1)

    def unpack(self, theta):
        n = self.n
        att = theta[:n] - theta[:n].mean()
        return att, theta[n : 2 * n], theta[2 * n], theta[2 * n + 1]

    def neg_log_likelihood(self, theta):
        att, dfn, home, rho = self.unpack(theta)
        lam = np.exp(home + att[self.h] + dfn[self.a])
        mu = np.exp(att[self.a] + dfn[self.h])

        tau = np.ones_like(lam)
        dtau_dloglam = np.zeros_like(lam)
        dtau_dlogmu = np.zeros_like(lam)
        dtau_drho = np.zeros_like(lam)

        m = self.is00
        tau[m] = 1 - lam[m] * mu[m] * rho
        dtau_dloglam[m] = dtau_dlogmu[m] = -lam[m] * mu[m] * rho
        dtau_drho[m] = -lam[m] * mu[m]
        m = self.is10
        tau[m] = 1 + mu[m] * rho
        dtau_dlogmu[m] = mu[m] * rho
        dtau_drho[m] = mu[m]
        m = self.is01
        tau[m] = 1 + lam[m] * rho
        dtau_dloglam[m] = lam[m] * rho
        dtau_drho[m] = lam[m]
        m = self.is11
        tau[m] = 1 - rho
        dtau_drho[m] = -1.0

        tau = np.maximum(tau, 1e-10)
        # Poisson log-probabilities without the constant -log(k!) terms.
        ll = np.log(tau) + self.x * np.log(lam) - lam + self.y * np.log(mu) - mu
        nll = -np.sum(self.w * ll)

        g_loglam = self.w * (self.x - lam + dtau_dloglam / tau)
        g_logmu = self.w * (self.y - mu + dtau_dlogmu / tau)
        n = self.n
        g_att = np.bincount(self.h, g_loglam, n) + np.bincount(self.a, g_logmu, n)
        g_att -= g_att.mean()  # chain rule through the centring
        g_dfn = np.bincount(self.a, g_loglam, n) + np.bincount(self.h, g_logmu, n)
        g_home = g_loglam.sum()
        g_rho = np.sum(self.w * dtau_drho / tau)
        return nll, -np.concatenate([g_att, g_dfn, [g_home, g_rho]])

    def fit(self):
        theta0 = np.zeros(2 * self.n + 2)
        theta0[2 * self.n] = 0.25  # home advantage ~1.28
        bounds = [(None, None)] * (2 * self.n + 1) + [(-0.5, 0.5)]
        result = minimize(self.neg_log_likelihood, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
        if not result.success:
            raise RuntimeError(f"Optimisation failed: {result.message}")
        return result


def fit_all(matches: list[dict], weights: np.ndarray):
    """Fit every team in `matches`. Returns ratings by team, home advantage, rho and the optimiser result."""
    teams = sorted({m["home"] for m in matches} | {m["away"] for m in matches})
    index = {t: i for i, t in enumerate(teams)}
    model = DixonColes(
        home_idx=np.array([index[m["home"]] for m in matches]),
        away_idx=np.array([index[m["away"]] for m in matches]),
        home_goals=np.array([m["home_goals"] for m in matches]),
        away_goals=np.array([m["away_goals"] for m in matches]),
        weights=weights,
        n_teams=len(teams),
    )
    result = model.fit()
    att, dfn, home, rho = model.unpack(result.x)
    ratings = {t: {"attack": math.exp(att[i]), "defence": math.exp(dfn[i])} for i, t in enumerate(teams)}
    return ratings, math.exp(home), float(rho), result


# --- Stage 3: fitted parameters ---------------------------------------------------------


def current_premier_league(matches: list[dict]) -> tuple[str, list[str]]:
    season = max(m["season"] for m in matches if m["league"] == "Premier League")
    teams = {m[side] for m in matches if m["league"] == "Premier League" and m["season"] == season
             for side in ("home", "away")}
    return season, sorted(teams)


def rescale(ratings: dict, teams: list[str]) -> dict[str, dict[str, float]]:
    """Ratings for `teams` only, with their attack geometric mean = 1."""
    scale = math.exp(sum(math.log(ratings[t]["attack"]) for t in teams) / len(teams))
    return {t: {"attack": ratings[t]["attack"] / scale, "defence": ratings[t]["defence"] * scale} for t in teams}


def check(ratings: dict, home: float, rho: float) -> list[str]:
    warnings = []
    if len(ratings) != EXPECTED_TEAMS:
        warnings.append(f"expected {EXPECTED_TEAMS} teams, got {len(ratings)}")
    if not HOME_ADVANTAGE_RANGE[0] <= home <= HOME_ADVANTAGE_RANGE[1]:
        warnings.append(f"home advantage {home:.3f} is outside the usual {HOME_ADVANTAGE_RANGE}")
    if not RHO_RANGE[0] <= rho <= RHO_RANGE[1]:
        warnings.append(f"rho {rho:.3f} is outside the usual {RHO_RANGE}")
    for team, r in ratings.items():
        if not (0.2 < r["attack"] < 5 and 0.2 < r["defence"] < 5):
            warnings.append(f"{team} has an extreme rating: attack {r['attack']:.2f}, defence {r['defence']:.2f}")
    return warnings


def plot(ratings: dict, home: float, rho: float, as_of: str, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
    names = list(ratings)
    att = [ratings[t]["attack"] for t in names]
    dfn = [ratings[t]["defence"] for t in names]
    mean_def = math.exp(sum(math.log(d) for d in dfn) / len(dfn))

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)
    ax.axvline(1.0, color=grid, lw=1, zorder=0)
    ax.axhline(mean_def, color=grid, lw=1, zorder=0)
    ax.scatter(att, dfn, s=64, color=blue, edgecolor="white", linewidth=2, zorder=3)
    x_span, y_span = max(att) - min(att), max(dfn) - min(dfn)
    for t, x, y in zip(names, att, dfn):
        # Put the label on the left if another dot sits where it would run to the right.
        crowded = any(
            0 < x2 - x < 0.15 * x_span and abs(y2 - y) < 0.03 * y_span for x2, y2 in zip(att, dfn)
        )
        ax.annotate(t, (x, y), xytext=(-7 if crowded else 7, 0), textcoords="offset points",
                    ha="right" if crowded else "left", va="center", fontsize=8.5, color=ink)

    ax.invert_yaxis()  # better defences (fewer goals conceded) at the top
    ax.set_xlabel("Attack  (higher scores more)", color=muted)
    ax.set_ylabel("Defence  (lower concedes less, shown higher)", color=muted)
    ax.set_title(
        f"Premier League attack and defence ratings, as of {as_of}\n"
        f"Home advantage {home:.2f}, rho {rho:.3f}. Lines mark the league average.",
        loc="left", fontsize=11, color=ink,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.text(0.99, 0.01, "Top right: strong at both ends", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=muted)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matches", default=".data/matches.csv", help="Stage 1 output (default .data/matches.csv)")
    parser.add_argument("--half-life", type=float, default=365, help="days until a match counts half (default 365)")
    parser.add_argument("--as-of", type=date.fromisoformat, help="date to measure 'days ago' from (default: latest match)")
    parser.add_argument("--out", default=".data/ratings.json", help="fitted parameters (default .data/ratings.json)")
    parser.add_argument("--csv", default=".data/ratings.csv", help="ratings table (default .data/ratings.csv)")
    parser.add_argument("--plot", default=".data/ratings.png", help="ratings chart (default .data/ratings.png)")
    parser.add_argument("--no-plot", action="store_true", help="skip the chart")
    args = parser.parse_args()

    # Stage 2: weight and fit.
    matches = load_matches(args.matches)
    as_of = args.as_of or max(m["date"] for m in matches)
    matches = [m for m in matches if m["date"] <= as_of]  # never fit on results after the as-of date
    weights, xi = time_weights([m["date"] for m in matches], as_of, args.half_life)
    all_ratings, home, rho, result = fit_all(matches, weights)

    print(f"Time weighting: half-life {args.half_life:g} days, xi = {xi:.5f}/day, as of {as_of}")
    print(f"  {len(matches)} matches, effective weight {weights.sum():.0f} "
          f"(newest {weights.max():.2f}, oldest {weights.min():.2f})")
    print(f"Maximum likelihood: {len(all_ratings)} teams, log-likelihood {-result.fun:.1f} "
          f"after {result.nit} iterations\n")

    # Stage 3: fitted parameters.
    season, current = current_premier_league(matches)
    ratings = rescale(all_ratings, current)
    order = sorted(ratings, key=lambda t: ratings[t]["attack"] / ratings[t]["defence"], reverse=True)

    out = {
        "as_of": as_of.isoformat(),
        "season": season,
        "half_life_days": args.half_life,
        "xi": xi,
        "matches": len(matches),
        "effective_matches": float(weights.sum()),
        "log_likelihood": -float(result.fun),
        "home_advantage": home,
        "rho": rho,
        "teams": {t: ratings[t] for t in order},
    }
    for path in (args.out, args.csv, None if args.no_plot else args.plot):
        if path and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "team", "attack", "defence"])
        for i, t in enumerate(order, 1):
            writer.writerow([i, t, f"{ratings[t]['attack']:.4f}", f"{ratings[t]['defence']:.4f}"])

    print(f"Fitted parameters: {2 * len(ratings)} team ratings + home advantage + rho\n")
    print(f"  Home advantage  {home:.3f}")
    print(f"  rho             {rho:.3f}\n")
    print(f"{season} Premier League (higher defence = concedes more):")
    print(f"{'#':>3}  {'Team':<18}{'Attack':>8}{'Defence':>9}")
    for i, t in enumerate(order, 1):
        print(f"{i:>3}  {t:<18}{ratings[t]['attack']:>8.2f}{ratings[t]['defence']:>9.2f}")

    for w in check(ratings, home, rho):
        print(f"WARNING: {w}", file=sys.stderr)

    written = [args.out, args.csv]
    if not args.no_plot:
        plot(ratings, home, rho, as_of.isoformat(), args.plot)
        written.append(args.plot)
    print(f"\nWritten: {', '.join(written)}")


if __name__ == "__main__":
    main()
