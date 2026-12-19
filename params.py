"""Stage 3 of the Dixon-Coles pipeline (see steps.md): the fitted parameters.

Reads the fit from Stage 2 (weights.py) and reduces it to the small set of numbers
the rest of the pipeline uses:

- an attack and a defence rating for each of the 20 current Premier League teams (40 numbers)
- one home advantage factor
- one rho for the low-score correction

Stage 2 rates every team it saw, Championship sides included, so its attack ratings
average 1 over all of them. Here they are rescaled so the 20 current teams' attacks
have a geometric mean of 1. Each defence is multiplied by the same factor, which
leaves every expected-goals value (attack x defence x home) unchanged.

A higher defence number means a team concedes more.

Usage:
    .venv/bin/python params.py                      # .data/params.json -> .data/ratings.json, .data/ratings.png
    .venv/bin/python params.py --no-plot
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys

EXPECTED_TEAMS = 20
HOME_ADVANTAGE_RANGE = (1.0, 1.5)
RHO_RANGE = (-0.25, 0.05)


def load_fit(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def rescale(fit: dict) -> dict[str, dict[str, float]]:
    """Ratings for the current Premier League teams, attack geometric mean = 1."""
    teams = {t: fit["teams"][t] for t in fit["current_premier_league"]}
    scale = math.exp(sum(math.log(r["attack"]) for r in teams.values()) / len(teams))
    return {t: {"attack": r["attack"] / scale, "defence": r["defence"] * scale} for t, r in teams.items()}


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
    parser.add_argument("--fit", default=".data/params.json", help="Stage 2 output (default .data/params.json)")
    parser.add_argument("--out", default=".data/ratings.json", help="Stage 3 parameters (default .data/ratings.json)")
    parser.add_argument("--csv", default=".data/ratings.csv", help="ratings table (default .data/ratings.csv)")
    parser.add_argument("--plot", default=".data/ratings.png", help="ratings chart (default .data/ratings.png)")
    parser.add_argument("--no-plot", action="store_true", help="skip the chart")
    args = parser.parse_args()

    fit = load_fit(args.fit)
    home, rho = fit["home_advantage"], fit["rho"]
    ratings = rescale(fit)
    order = sorted(ratings, key=lambda t: ratings[t]["attack"] / ratings[t]["defence"], reverse=True)

    out = {
        "as_of": fit["as_of"],
        "home_advantage": home,
        "rho": rho,
        "teams": {t: ratings[t] for t in order},
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["rank", "team", "attack", "defence"])
        for i, t in enumerate(order, 1):
            writer.writerow([i, t, f"{ratings[t]['attack']:.4f}", f"{ratings[t]['defence']:.4f}"])

    print(f"Fitted parameters as of {fit['as_of']}: {2 * len(ratings)} team ratings + home advantage + rho\n")
    print(f"  Home advantage  {home:.3f}")
    print(f"  rho             {rho:.3f}\n")
    print(f"{'#':>3}  {'Team':<18}{'Attack':>8}{'Defence':>9}")
    for i, t in enumerate(order, 1):
        print(f"{i:>3}  {t:<18}{ratings[t]['attack']:>8.2f}{ratings[t]['defence']:>9.2f}")

    warnings = check(ratings, home, rho)
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    written = [args.out, args.csv]
    if not args.no_plot:
        plot(ratings, home, rho, fit["as_of"], args.plot)
        written.append(args.plot)
    print(f"\nWritten: {', '.join(written)}")


if __name__ == "__main__":
    main()
