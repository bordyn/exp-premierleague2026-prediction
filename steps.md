# Dixon-Coles: from input data to result

Dixon-Coles turns a list of past results into win, draw and loss probabilities in five stages.

1. Input data: past matches, scores, dates
2. Weight and fit: time decay, maximum likelihood
3. Fitted parameters: attack, defence, home advantage, rho
4. Scoreline matrix: Poisson grid with tau correction
5. Result probabilities: win, draw, loss, totals

---

## Stage 1: Input data

Each past match is one row with just four facts:

| Date   | Home           | Away           | Score |
|--------|----------------|----------------|-------|
| Dec 13 | Crystal Palace | Man United     | 2-1   |
| Dec 5  | Man United     | Coventry       | 3-1   |
| Nov 28 | Man United     | Brentford      | 0-4   |

Typically you'd use two to three seasons of results, around 1,000 matches. Some versions swap actual goals for xG.

## Stage 2: Weight and fit

- **Time weighting.** Each row gets a weight of `e^(−ξ × days ago)`. With a half-life of about a year, last week's match counts close to 1.0, while one from a year ago counts about 0.5.
- **Maximum likelihood.** For any guess at the parameters, the model calculates how probable every actual scoreline was, multiplied together across all matches. An optimiser keeps adjusting the parameters until that combined probability is as high as possible. The weights make recent matches pull harder on the answer.

## Stage 3: Fitted parameters

The output is a small set of numbers:

- An **attack** and **defence** rating for each of the 20 teams, so 40 numbers
- One **home advantage** factor, typically around 1.2–1.3
- One **ρ (rho)** for the low-score correction, usually around −0.1

Illustrative values: United attack 1.0 and defence 1.1; Forest attack 0.85 and defence 1.05.

## Stage 4: Scoreline matrix for one match

1. Calculate expected goals:
   - United (home): λ = 1.6
   - Forest (away): μ = 1.17
2. Use the Poisson formula, `P(k) = λ^k × e^(−λ) / k!`, to get each team's chance of scoring 0, 1, 2 and so on, usually up to about 10 goals.
3. Multiply the two to build a grid of every scoreline from 0-0 to 10-10.
4. Apply the τ correction to just the low-score cells:

| Scoreline | Adjustment τ |
|-----------|--------------|
| 0-0       | 1 − λμρ      |
| 1-0       | 1 + μρ       |
| 0-1       | 1 + λρ       |
| 1-1       | 1 − ρ        |
| Others    | 1            |

## Stage 5: Result probabilities

Sum regions of the grid:

- Cells where United score more: **United win ≈ 46%**
- The diagonal: **draw ≈ 27%**
- Cells where Forest score more: **Forest win ≈ 27%**

The same grid also gives over/under 2.5 goals, both teams to score, and exact-score odds. For a season projection, repeat stages 4 and 5 for every remaining fixture and either sum expected points or run thousands of simulations.
