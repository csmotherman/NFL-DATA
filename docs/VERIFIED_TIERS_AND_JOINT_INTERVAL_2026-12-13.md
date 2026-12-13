# Verified workload tiers and adaptive rating weights

Consolidated workflow 49076826714, job 150962663497 passed. Reused verified artifacts, matched keys and actual outcomes; no retrospective actual workload filter.

| Season | Role | Prior-only high workload player-games | Prior3 yard MAE | Factorized player MAE | Paired delta 95% game bootstrap |
|---|---|---:|---:|---:|---|
| 2025 | Receiver | 1190 | 31.11793 | 28.27483 | [-3.69775,-2.02902] |
| 2025 | Rusher | 516 | 33.04651 | 30.27397 | [-4.05727,-1.54397] |
| 2026 | Receiver | 794 | 32.39966 | 29.54485 | [-3.82872,-1.81772] |
| 2026 | Rusher | 349 | 33.86915 | 31.63254 | [-3.85525,-.67234] |

High workload defined by prior-three mean >=5 identified targets or >=10 designed runs; includes future zero usage. Incremental player effect vs factorized units smaller: 2025 receiver -.10177, rusher +.24460; 2026 receiver -.26739 (interval excludes zero), rusher -.23702. No official stat or active roster claim.

Adaptive raw/adjusted blend: constrained weighted least squares on earlier annual prediction rows only. 2026 weights: overall EPA, success rate, sack rate 1; neutral .77156; dropback .76865; motion .33793; rush .12463; play action .04773; blitz/no blitz/third-long/deep targets 0. Most gains small/uncertain; only 2026 success-rate interval excludes zero. No production selection or independently untouched confirmation.

## New joint interval research
A candidate drive start is not necessarily an adjacent true possession. Rebuild observed same-half start-to-start intervals from audited PBP; reconcile cumulative scoring against pre-snap scoreboard; include points for and against, elapsed clock, next field, same offense, and current candidate scrimmage snaps. Audit skipped drive IDs, outside-candidate scoring and zero elapsed intervals. Exclude terminal, half-crossing and quarantined intervals, report exclusions. Compare contextual empirical joint donor draws against permutation of identical marginals using scaled energy and compound-event Brier scores on 2023–26 chronological folds. Fixed scales and 64 draws are exploratory. Does not model terminal states, player allocations, future game sequences or complete pregame simulations. Code/tests/workflow committed, full validation pending. Production unchanged.
