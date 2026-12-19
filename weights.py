"""Stage 2 of the Dixon-Coles pipeline (see steps.md): weight and fit.

Reads the matches from Stage 1 (matches.py), gives each one a time-decay weight
of e^(-xi * days ago), then finds the parameters that maximise the weighted
Dixon-Coles log-likelihood:

    home goals ~ Poisson(lambda),  lambda = attack[home] * defence[away] * home_advantage
    away goals ~ Poisson(mu),      mu     = attack[away] * defence[home]

with the tau correction for 0-0, 1-0, 0-1 and 1-1 controlled by rho. A higher
defence number means a team concedes more. Attack ratings are scaled so their
geometric mean is 1.

Every team in the input gets ratings, including relegated and Championship
sides, because they are the opponents that the current teams' ratings are
measured against. The printed table shows only this season's Premier League teams.

Usage:
    .venv/bin/python weights.py                          # .data/matches.csv -> .data/params.json
    .venv/bin/python weights.py --half-life 180 --as-of 2026-12-19
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date

import numpy as np
from scipy.optimize import minimize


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matches", default=".data/matches.csv", help="Stage 1 output (default .data/matches.csv)")
    parser.add_argument("--out", default=".data/params.json", help="fitted parameters (default .data/params.json)")
    parser.add_argument("--half-life", type=float, default=365, help="days until a match counts half (default 365)")
    parser.add_argument("--as-of", type=date.fromisoformat, help="date to measure 'days ago' from (default: latest match)")
    args = parser.parse_args()

    matches = load_matches(args.matches)
    as_of = args.as_of or max(m["date"] for m in matches)
    matches = [m for m in matches if m["date"] <= as_of]  # never fit on results after the as-of date

    weights, xi = time_weights([m["date"] for m in matches], as_of, args.half_life)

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

    latest_season = max(m["season"] for m in matches if m["league"] == "Premier League")
    current_pl = sorted(
        {m[side] for m in matches if m["league"] == "Premier League" and m["season"] == latest_season for side in ("home", "away")}
    )

    params = {
        "as_of": as_of.isoformat(),
        "half_life_days": args.half_life,
        "xi": xi,
        "matches": len(matches),
        "effective_matches": float(weights.sum()),
        "log_likelihood": -float(result.fun),
        "home_advantage": math.exp(home),
        "rho": float(rho),
        "current_premier_league": current_pl,
        "teams": {
            t: {"attack": math.exp(att[i]), "defence": math.exp(dfn[i])} for i, t in enumerate(teams)
        },
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)

    print(f"Time weighting: half-life {args.half_life:g} days, xi = {xi:.5f}/day, as of {as_of}")
    print(f"  {len(matches)} matches, effective weight {weights.sum():.0f} "
          f"(newest {weights.max():.2f}, oldest {weights.min():.2f})")
    print(f"Maximum likelihood: log-likelihood {-result.fun:.1f} after {result.nit} iterations")
    print(f"  home advantage {math.exp(home):.3f}, rho {rho:.3f}\n")
    print(f"{latest_season} Premier League teams, by attack / defence (higher defence = concedes more):")
    print(f"{'Team':<18}{'Attack':>8}{'Defence':>9}")
    for t in sorted(current_pl, key=lambda t: att[index[t]] - dfn[index[t]], reverse=True):
        print(f"{t:<18}{math.exp(att[index[t]]):>8.2f}{math.exp(dfn[index[t]]):>9.2f}")
    print(f"\n{len(teams)} teams' parameters written to {args.out}")


if __name__ == "__main__":
    main()
