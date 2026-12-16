# Play-level matchup findings and tactical compatibility experiment

Verified: workflow 49074742280, job 150956033237, success. 222,279 eligible regulation scrimmage plays in 2020–2026 (season counts 32296,33674,33356,33678,33161,32623,23491). Tests passed.

2025 matched comparisons: context vs context + specific offense/defense residuals:
- Dropback log loss .57433055 vs .57507754 (32623 plays). Paired delta .00074699, game bootstrap interval [-.00130443,.00307144].
- EPA conditional on realized play family MAE .75904166 vs .76169256 (32623 plays), delta .00265090, interval [.00113424,.00403398].
- Sack probability conditional on dropback log loss .23813242 vs .24095733 (19618 plays), delta .00282491, interval [.00105499,.00472053].
- In 2026, context+specific dropback log loss .57143478 vs context .56924862; sack log loss .24390117 vs .23961312. No promotion.
- Conditioning on realized subtype is diagnostic only: sacks, scrambles and actual targets are outcomes, not known calls.

The residual model's poor results do not establish that team identity or matchup interactions are unimportant. Its fixed smoothing and generic residual design may be inadequate; actual down/distance/score context is a strong baseline. EPA mean prediction should also be judged with MSE, not just MAE. Further research should evaluate calibrated distributions and aggregate results, not expect precise single-play predictions.

New experiment: FTN blitz exposure (at least one blitzer) conditional on dropback; heavy defensive box (8+) conditional on designed rush. Historical offensive efficacy difference between exposure and non-exposure, shrunk by sample size, interacts with the opponent's historical exposure rate. Include both unit histories and compare direct EPA with predicted-exposure-weighted conditional EPA. No actual test exposure in the marginal EPA forecast. Prior eight charted games, earlier calendar dates and weeks; 2024–26 annual holdouts. Report missingness, game-cluster uncertainty and matched samples. No causal claims, verified personnel inputs, opponent-strength adjustment or production changes. Workflow not yet verified.
