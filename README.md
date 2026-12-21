# Premier League 2026-27 prediction

Predicts every remaining Premier League fixture of the 2026-27 season and projects the final table, using the **Dixon-Coles model**. This model is a standard way to turn past scores into match probabilities.

For each fixture you get:
- expected goals for each side
- win, draw and loss probabilities
- the chances of over 2.5 goals and of both teams scoring
- the most likely score

For the season you get each team's expected points and its chances of winning the title, finishing in the top four, or being relegated.

## The statistics

The model treats football as a game of counting goals. The approach comes from Dixon and Coles (1997), *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*. [steps.md](steps.md) has a shorter walk-through with a worked example.

### 1. Goals follow a Poisson distribution

Goals are rare, roughly independent events, so the number a team scores in a match is modelled as Poisson. If a team is expected to score $\lambda$ goals, the chance it scores exactly $k$ is

$$P(k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

Each fixture gets two expected-goals values: $\lambda$ for the home side and $\mu$ for the away side.

### 2. Attack, defence and home advantage

Each team has an **attack** rating (how much it scores) and a **defence** rating (how much it concedes, so **higher is worse**). A single **home advantage** factor applies to every match:

$$\lambda = \text{attack}_{home} \times \text{defence}_{away} \times \text{home advantage}$$

$$\mu = \text{attack}_{away} \times \text{defence}_{home}$$

For example, an attack of 1.2 means 20% more goals than an average attack. Playing at home multiplies the home side's expected goals by about 1.2.

### 3. The low-score correction ($\tau$, $\rho$)

Two independent Poisson distributions don't produce quite the right number of 0-0, 1-0, 0-1 and 1-1 results. Real matches have more 0-0 and 1-1 draws than that predicts. Dixon and Coles multiply those four scorelines by a factor $\tau$ that depends on one parameter, $\rho$:

| Score | $\tau$ |
|---|---|
| 0-0 | $1 - \lambda\mu\rho$ |
| 1-0 | $1 + \mu\rho$ |
| 0-1 | $1 + \lambda\rho$ |
| 1-1 | $1 - \rho$ |
| any other | 1 |

$\rho$ is usually slightly negative (around −0.1). That makes 0-0 and 1-1 more likely and 1-0 and 0-1 less likely.

### 4. Recent matches count more

A team's strength changes over time. A match played $t$ days ago is given the weight

$$w = e^{-\xi t}, \qquad \xi = \frac{\ln 2}{\text{half-life}}$$

With the default half-life of 365 days, last week's match counts almost fully and a match from a year ago counts half. A shorter half-life follows recent form more closely, but each rating then rests on fewer matches, so the ratings get noisier.

### 5. Fitting by maximum likelihood

For any set of ratings, the model can work out how probable every actual past score was. **Maximum likelihood** looks for the ratings that make those past scores as probable as possible. In practice the model adds up each match's weighted log-probability:

$$\log L = \sum_{\text{matches}} w \left[ \log\tau + \log P_{\text{Poisson}}(x; \lambda) + \log P_{\text{Poisson}}(y; \mu) \right]$$

Here $x$ and $y$ are the home and away goals in that match. SciPy's L-BFGS-B optimiser finds the maximum, using the exact gradient worked out by hand. About 1,200 matches over three seasons give one attack and one defence rating per team, plus home advantage and $\rho$.

Two details:
- **Ratings only matter relative to each other.** Doubling every attack and halving every defence predicts exactly the same goals. The attack ratings are therefore scaled so that the 20 current teams average 1.0, and the defence ratings are adjusted to keep every prediction the same.
- **Promoted teams' earlier seasons are included.** Their Championship matches are fitted too, which gives them a rating from more than half a season of results. Championship opponents get ratings as well, but they are only used as reference points.

### 6. From ratings to probabilities

For each fixture the model builds a grid of every score from 0-0 to 10-10:

$$P(\text{home } i, \text{away } j) = \tau(i, j) \cdot P(i; \lambda) \cdot P(j; \mu)$$

Adding up parts of the grid gives the results:
- **home win:** cells where $i > j$
- **draw:** the diagonal, where $i = j$
- **away win:** cells where $i < j$
- **over 2.5 goals:** cells where $i + j > 2$
- **both teams score:** cells where $i, j \ge 1$

#### Worked example: Man United v Nott'm Forest

This example uses the ratings fitted on results up to 19 December 2026: home advantage 1.194 and $\rho = -0.098$.

| | Attack | Defence |
|---|---|---|
| Man United (home) | 1.077 | 1.430 |
| Nott'm Forest (away) | 0.922 | 1.164 |

**Step 1: expected goals.**

$$\lambda = 1.077 \times 1.164 \times 1.194 = 1.50 \qquad \mu = 0.922 \times 1.430 = 1.32$$

**Step 2: each side's goal probabilities.** Put each expected-goals value into the Poisson formula. For example, United score exactly one goal with probability $1.50^1 e^{-1.50} / 1! = 33.5\%$.

| Goals | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Man United, $P(i; 1.50)$ | 22.4% | 33.5% | 25.1% | 12.5% | 4.7% | 1.4% |
| Nott'm Forest, $P(j; 1.32)$ | 26.8% | 35.3% | 23.3% | 10.2% | 3.4% | 0.9% |

**Step 3: multiply to fill the grid.** Each cell is the home probability for its row times the away probability for its column. For example, 1-0 is $33.5\% \times 26.8\% = 9.0\%$.

**Step 4: apply $\tau$ to the four low-score cells.**

| Score | Before | $\tau$ | After |
|---|---|---|---|
| 0-0 | 6.0% | $1 - 1.50 \times 1.32 \times (-0.098) = 1.194$ | 7.1% |
| 1-0 | 9.0% | $1 + 1.32 \times (-0.098) = 0.871$ | 7.8% |
| 0-1 | 7.9% | $1 + 1.50 \times (-0.098) = 0.853$ | 6.7% |
| 1-1 | 11.8% | $1 - (-0.098) = 1.098$ | 13.0% |

Together the four corrections add exactly as much probability as they take away. With a negative $\rho$, probability moves out of the 1-0 and 0-1 wins and into the 0-0 and 1-1 draws.

The finished grid, cut off at 4 goals (rows are United's goals, columns are Forest's):

| United \ Forest | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **0** | 7.1 | 6.7 | 5.2 | 2.3 | 0.8 |
| **1** | 7.8 | **13.0** | 7.8 | 3.4 | 1.1 |
| **2** | 6.7 | 8.8 | 5.8 | 2.6 | 0.8 |
| **3** | 3.3 | 4.4 | 2.9 | 1.3 | 0.4 |
| **4** | 1.3 | 1.7 | 1.1 | 0.5 | 0.2 |

Values are percentages. The full grid runs to 10-10 and adds up to 100%.

**Step 5: add up the regions.**

| Outcome | Cells added | Probability |
|---|---|---|
| Man United win | below the diagonal (1-0, 2-0, 2-1, …) | 40.3% |
| Draw | the diagonal (0-0, 1-1, 2-2, …) | 27.4% |
| Nott'm Forest win | above the diagonal (0-1, 0-2, 1-2, …) | 32.3% |
| Over 2.5 goals | cells where the two scores add to 3 or more | 53.4% |
| Both teams score | every row and column except 0 | 58.0% |
| Most likely score | the largest cell | 1-1 (13.0%) |

### 7. Monte Carlo season simulation

To project the final table, every remaining fixture is played out by drawing a random score from its grid. The simulated points are added to the current table. Doing this thousands of times gives each team a range of final points and positions. Their title, top-four and relegation chances are the share of runs in which those outcomes happen. Ties are broken on goal difference, then goals scored.

## Project layout

| File | Stage | What it does |
|---|---|---|
| [matches.py](matches.py) | 1 | Downloads past results for every current Premier League team |
| [parameters.py](parameters.py) | 2–3 | Weights the matches by date, fits the model, writes the ratings |
| [prediction.ipynb](prediction.ipynb) | 4–5 | Predicts every remaining fixture and simulates the season |
| [steps.md](steps.md) | | Short walk-through of the model with a worked example |

**Data sources**
- [football-data.co.uk](https://www.football-data.co.uk): Premier League and Championship results, with xG for the current season.
- [fixturedownload.com](https://fixturedownload.com): the full fixture list, plus results football-data.co.uk hasn't posted yet (it is usually a few days behind).

## Running the prediction

You need Python 3.11 or later and an internet connection. Run every command from the project folder.

**1. Set up the environment** (once)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Download the results**

```bash
.venv/bin/python matches.py --out=.data/matches.csv
```

This gets the current season and the two before it, from both the Premier League and the Championship. Add `--seasons 4` for more history, or `--pl-only` to skip the Championship. Give `--out=.data/matches.csv` as shown, because the next steps read from there.

**3. Fit the model**

```bash
.venv/bin/python parameters.py
```

This prints the 20 teams' ratings and writes them to `.data/ratings.json`. It also writes `.data/ratings.png`, a chart of attack against defence. Add `--half-life 180` to give recent form more weight. Add `--as-of 2026-12-01` to fit only on results up to that date, for example to backtest.

**4. Predict and simulate**

Open [prediction.ipynb](prediction.ipynb) and run all cells, or run it from the terminal:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace prediction.ipynb
```

`N_SIMULATIONS` in the first code cell sets how many times the season is simulated. 1,000 is quick. 10,000 makes the simulated percentages steadier.

**To refresh after a new matchday**, repeat steps 2 to 4.

In VS Code, the **matches.py** and **parameters.py** entries in the Run and Debug view run steps 2 and 3 with the same arguments.

### Output

| File | Contents |
|---|---|
| `.data/matches.csv` | Every past match used: date, teams, score, league, season, xG |
| `.data/ratings.json`, `.data/ratings.csv` | Attack and defence per team, home advantage, $\rho$, fit details |
| `.data/ratings.png` | Attack against defence chart |
| `.result/prediction.csv` | One row per remaining fixture: expected goals, win, draw and loss probabilities, over 2.5, both teams to score, most likely score, expected points, simulated results |
| `.result/table.csv` | Projected final table: expected points with a 10th–90th percentile range, expected position, and title, top-four and relegation chances |

## Limitations

- **Goals only.** The model uses final scores. It knows nothing about injuries, transfers, managers, red cards or fixture congestion.
- **Each team's strength is a weighted average over time.** A team that has suddenly got much better or worse takes a while to show it, unless you shorten the half-life.
- **Championship results aren't adjusted for the weaker league.** Promoted teams may be rated a little too high early in the season.
- **The same ratings are used for the whole season.** The simulation doesn't update team strengths as simulated results come in, so its range of outcomes is likely a little too narrow.

## License

[MIT](LICENSE)
