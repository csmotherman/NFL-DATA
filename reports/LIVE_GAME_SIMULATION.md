# Fresh game simulation

The website now generates a regulation game on demand from the same prior-only historical snap transition donor pool used by the research model. It starts with a paired historical opening-state draw, then samples each next transition based on the simulated down, distance, yard line, score margin, clock, half, timeouts and team. Each run has an independent seed and common path-level player usage draws. Field and clock constraints reject impossible transitions; an invalid complete path is discarded rather than repaired after the fact.

This is the **unweighted** sequential kernel, not the post-hoc weighted forecast ensemble: the site keeps the calibrated pregame forecast and fantasy projections separate. No final score is supplied to or forced by the interactive engine. Team and player scoring and geometry are validated, and special-teams, penalties and conversion scores may be bundled, as in the underlying research engine. This is regulation only; lineups are unverified.

The artifact export is pinned to the source data for the currently published forecast snapshot. Re-export whenever a new forecast is published; the UI refuses stale model data. The workflow validates 256 seeds per matchup against archived unweighted mean scores and validates the desktop/mobile UI before publishing.
