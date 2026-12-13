# Verified full-path script results and play family volume research

Workflow 49125266883, job 151115467013 passed. All 466 games and 29,824 score draws replayed exactly; stored opening states and candidate interval event paths. Exact archived score match does not independently establish that original unsaved paths were identical.

| Season | Variant | Joint energy | Halftime margin CRPS | Total snaps CRPS | Compound Brier |
|---|---|---:|---:|---:|---:|
|2025|historical script|1.369258|5.831641|4.158032|.126770|
|2025|simulation|1.365536|5.770980|4.241197|.126707|
|2025|hybrid|1.359745|5.620761|4.319567|.126649|
|2026|historical script|1.407633|5.772609|4.343489|.130301|
|2026|simulation|1.397766|5.628969|4.345308|.129370|
|2026|hybrid|1.387939|5.392522|4.339518|.127694|

2026 hybrid vs simulation joint energy CI [-.017524,-.002677], compound Brier [-.003404,-.000222], half-margin CRPS [-.382854,-.086720]. 2025 half-margin CI [-.265384,-.037078] but snaps CRPS worsens [.034150,.123700]. 2026 snaps CRPS interval includes zero. 2026 total snap MAE 6.13692 -> 6.15117; half margin MAE 8.02159 -> 7.69881. Score reweighting helps game-script scores but does not reliably improve volume. No independent prospective or production claim.

## Play family volume experiment
Reconstruct historical candidate start and scrimmage population using the same audited masks and drive IDs; require drive counts match saved snaps, reconcile aggregate team dropbacks/runs against raw regulation counts, explicitly exclude games with discrepancies. Fit prior-date/week hierarchical rate by drive-start lead, clock and field, with optional shrunk eight-game offense/opponent deviations. Compare to last-three team share on identical simulated interval snap counts, binomial allocations with common uniforms, and independent per-team last-eight historical count-pair baseline. Test hybrid versus unweighted identical paths for contextual unit variant. Exact conservation of modeled dropbacks + designed runs = simulated scrimmage snaps; save per-path team-family draws. Not official pass attempts or carries; sacks/scrambles classified as dropbacks. Drive-start context is approximate, no intra-drive state updates, outcome/yardage coherence, player allocation or personnel effects. Fixed shrinkage and 64 draws; validation pending, no production promotion.
